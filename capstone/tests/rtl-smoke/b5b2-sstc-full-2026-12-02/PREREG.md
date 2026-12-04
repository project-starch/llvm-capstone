# b5b2-sstc-full-2026-12-02: Sstc and the time CSR on the Full arm, on the rtl lane's experiment seal (PREREG)

Runtime lane, 2026-12-02. Written before any boot of the Full experiment seal and before this kit's twin replay is
read. It is the Full counterpart of b5b2-sstc-plain-2026-12-01; the lead asked for Sstc, measured.

## The seal, and what it changes

The seal is the rtl lane's crevoke-sstc-exp eb0eed044, sealed as a named experiment (lane record 6a09f19357fb):
caplifive_…-r80-r77-crevx-sstc_eb0eed044.bit, sha256
3e1a57b06efd52cda16fbd28f0e26caa57d0faddf515c17519eae3c0ac5b07ba. The fallback is b42c8c644. It carries two changes
against b42c8c644:
- **The hardware time CSR and Sstc,** the same lines as the Plain experiment (c2733742c).
- **The one-pass CREVOKE (L3, chunk 15)** and its boundary-check fix.

So the step b42c8c644 → this seal is NOT a single variable on Full. The step that isolates Sstc here is the DTB step
(b)→(c). The rtl lane's session on this seal checks its functions first (crevcost ids and checksums, window arms,
corrupt-pointer arms, sstc.S). **A miss there voids these readings too.**

## The configurations, on the same images

| | bitstream | DTB riscv,isa | images |
|---|---|---|---|
| (a) | b42c8c644 | rv64imafdc | the campaign's CF rows (no new boot) |
| (b) | the experiment seal | rv64imafdc | the campaign's CF-B5TL1-<g> payloads, unchanged |
| (c) | the experiment seal | **rv64imafdc_sstc** | CFs-<g>: the campaign's SP-B5TL1-<g> overlays with only the DTB changed |

**What "only the DTB changed" means, checked.** CFs-<g>'s kernel Image differs from the campaign CF-B5TL1-<g> Image in
15 byte runs. All of them lie inside the two copies of the version string (0xc456ed, 0x109d9c3) and the GNU build-id
note (0xcb6558). The overlays' overlay-files.sha256 are equal, and the firmware carries FW_FAST_RDTIME.

| image | sha256 | bytes |
|---|---|---|
| CF-B5TL1-g4mk (a, b) | e82d42ebe558cb18ba37eb63983fda8dc1b59902712dbdddb5d7a219244ec9ef | 19,565,064 |
| CF-B5TL1-g1b (a, b) | 592d6e9bef95d83c51408fe739fb4a70b629dd2b1cf47525a388871360ed2f2b | 19,565,064 |
| CFs-g4mk (c) | eb31fbee148268c56785054315256e17e27eef832bcd7aba74dfca03da919bd9 | 19,565,064 |
| CFs-g1b (c) | 2c76f0e22ed9de2400e0a699fb61b650587051abc838d1875809ac6070f51489 | 19,565,064 |

## Twin replay (before any boot)

CFs-g4mk runs on qemu-crv by camp-twin.sh's recipe with `sstc on`, so run-trap-q-long.sh and boot-long.py pass
`-cpu rv64,sstc=true,…`. Required before any boot:
- QSTEP-END rc=0;
- grade-spec-chain-v2 (g4mkroot) PASS, with every hash equal to the twin's;
- the kernel's "Timer interrupt in S-mode is available via sstc extension".

This is read into an amendment.

## The session (proposed)

It runs on the board that holds the rtl lane's experiment session, after that session's functional gates and cost
images, with the seal still resident. The boots are **(b) CF-g4mk, (c) CFs-g4mk, (b) CF-g4mk, (c) CFs-g4mk, (b) CF-g1b,
(c) CFs-g1b**, then the flash back to b42c8c644.

On the raw capture:
- every boot's OpenSBI extension line names sstc;
- the kernel's Sstc timer line is present in (c) and absent in (b).

A configuration-check failure stops the session. The read gate and grading are the campaign's.

## Predictions (before any reading)

- **F1.** Every boot passes, and every hash equals the twin's.
- **F2.** (c) is faster than (b) on every stage, by 0.0-1.0 %. This is the kernel-side Sstc part only: Linux programs
  stimecmp itself instead of an SBI call per tick. The time CSR is in both (b) and (c).
- **F3, no band:** (b) against (a). It mixes the time CSR, OpenSBI's stimecmp, and the one-pass CREVOKE on the SPEC
  stages' length-1 runs. It is reported as read, attributed to none of them.

## Does not establish

- Sstc's whole gain on Full, because of the confound above. The Plain kit reads the whole gain on Plain.
- Any campaign row: the seal is an experiment.

## Amendment 1 (runtime lane, 2026-12-02): the twin replay read; the chaining; before any boot

**Twin: PASS, as required.** CFs-g4mk ran on qemu-crv by camp-twin.sh's recipe with `sstc on`, so the CPU string is
`-cpu rv64,sstc=true,x-capstone-trap-route=true,…` (boot log trapk/run-sstc-CFs-g4mk). In that run:
- **Firmware.** OpenSBI prints `Boot HART ISA Extensions  : time,sstc`.
- **Kernel.** It prints `riscv-timer: Timer interrupt in S-mode is available via sstc extension`.
- **Grade.** grade-spec-chain-v2.py with g4mkroot reads PASS: specdiff 1/1, 557 hashes, 0 differing from the Plain
  campaign twin's. No OOM or kill line.
- **The kernel-line check separates the configurations.** The sstc=false CF250 twin's log carries that line 0 times.

**The chaining.** The rtl lane wrote it into its 5 Dec pre-registration.
- Its experiment session ends without its flash-back, and this session runs next on the same board with the seal
  resident.
- On any functional-gate miss there, this session does not run; the board lane reports the miss here first, and the
  board returns to b42c8c644 at the rtl session's end.
- This session ends with the flash back to b42c8c644.

## Amendment 2 (runtime lane, 2026-12-02): F2 misses on perlbench; an interrupt-count probe, before its twin read and any boot

**The perlbench readings so far** (sstcf-b3-20261201T1830, board 3, eb0eed044 resident). Each is makerand's
`@@SPEC-END up1 − up0`:

| boot | config | uart sha256 (first 16) | perlbench, s |
|---|---|---|---|
| 01 | (b) CF-B5TL1-g4mk | effa8c72354e40d9 | 275.56 |
| 02 | (c) CFs-g4mk | a66dec31adf7f5fb | 283.60 |
| 03 | (b) CF-B5TL1-g4mk | 3883dbf149bc2dd6 | 275.32 |
| 04 | (c) CFs-g4mk | 1ac7baf9c01eb65a | 283.81 |

- **The config checks passed on every boot.** Every boot names sstc in OpenSBI's extension line. The kernel's Sstc
  timer line is present in (c) and absent in (b).
- **(c) reads 3.0 % slower than (b),** with each pair within 0.1 %.
- **F2 (c faster by 0.0-1.0 %) MISSES on perlbench.** On Plain the same step reads −0.34 % (b5b2-sstc-plain).
- **The two DTBs differ ONLY in riscv,isa.** dtc of caplifive-b5b2.dtb against caplifive-b5b2-sstc.dtb gives a one-line
  diff.
- **In (b) OpenSBI takes its Sstc branch** (extension line "time,sstc"). So the only difference is who writes stimecmp:
  - (b): the kernel's SBI set_timer → M → csrw stimecmp → mret;
  - (c): the kernel's direct csrw (linux-6.1 timer-riscv.c:32-46).

**The probe.** IRQb-g4mk and IRQc-g4mk are built by sstcexp/irq/build-irq.sh. They take the CFs-g4mk overlay, and its
/init adds two lines (`@@IRQ`, the numeric rows of /proc/interrupts; `@@IRQSTAT`, /proc/stat intr and ctxt) at five
points:
- before and after a 30 s sleep;
- after a 200,000-iteration shell loop;
- before and after the perl makerand stage, which is unchanged.

The two images differ only in the DTB, as (b) and (c) do. FW_FAST_RDTIME is on, and the images are 19,565,064 B:

| image | sha256 |
|---|---|
| IRQb-g4mk | 0ddd1b03288a5012a5e3bc1e26e736de1aa81e70ef9a5620320cda65cecf3339 |
| IRQc-g4mk | 856d53c6c2bef83db9d6504662c86db2cb536531f5e555955ab8d878bb3adeb2 |

**Twin.** sstcexp/irq/twin-irq.sh runs IRQc with sstc on and IRQb with sstc off. Required before any boot:
- QSTEP-END rc=0;
- grade-spec-chain-v2 PASS;
- every `@@IRQ` and `@@IRQSTAT` line present at all five points.

This is read into the next amendment.

**The boots (proposed):** on eb0eed044 in one session, IRQb-g4mk, then IRQc-g4mk, then the flash back to b42c8c644. The
read gate and grading are the campaign's.

**Reading.** The timer-interrupt rate is the riscv-timer row's delta over the uptime delta, read separately for the
sleep, the loop and the stage, and likewise intr/s and ctxt/s.

**Predictions (before any reading), no band:**
- **Q1, count.** If (c)'s timer-interrupt rate during the stage is at least 10 % above (b)'s, the 3.0 % is an
  interrupt-count effect: spurious or extra timer interrupts.
- **Q2, cost.** If the rates agree within 2 %, the 3.0 % is a per-interrupt cost on the direct-csrw path, and the
  count question is closed.
- **Q3.** perlbench repeats its (b) and (c) values within 0.5 %, so the probe lines do not perturb the stage.
- A rate between 2 % and 10 % above is reported as read, attributed to neither.

## Amendment 3 (runtime lane, 2026-12-02): the probe's rc defect fixed, new images, the twin read; before any boot

**Defect in Amendment 2's /init, found by the board lane before the twin read.** In Amendment 2's irqprobe-init, the
`irqsnap stage1-$n` line came between `bounded … run.sh` and `rc=$?`. So `@@QSTEP-END … rc=` read irqsnap's status,
always 0, and grade v2's QSTEP rc term could not fire.
- **Fix.** `rc=$?` now comes straight after `bounded`, and irqsnap follows it (irqprobe-init in this commit).
- **Both images were rebuilt.** Amendment 2's two sha256s are withdrawn and must not be booted.
- **The v1 twin is also withdrawn.** It ran the defective init and was stopped part-way.

| image | sha256 | bytes |
|---|---|---|
| IRQb-g4mk | 5941596861fb1e91acf73e16a59a444e3c286cbe4b254032205cb6099b5025c2 | 19,565,064 |
| IRQc-g4mk | 08ddf5cad29d55650fc384dbb6f18714df3356e49e129d49d65161eccdac9ac7 | 19,565,064 |

Each image's embedded overlay carries the fixed init. This was checked by extracting init from IRQc-g4mk/overlay.cpio.

**Twin: PASS, as required.** sstcexp/irq/twin-irq.sh ran IRQc (sstc on) and IRQb (sstc off) on the fixed images.

| | IRQc (sstc on) | IRQb (sstc off) |
|---|---|---|
| QSTEP-END | rc=0 | rc=0 |
| grade-spec-chain-v2, g4mkroot | PASS, done=yes | PASS, done=yes |
| @@IRQ / @@IRQSTAT lines | 5 / 5 | 5 / 5 |
| OpenSBI extension line | time,sstc | time |
| kernel Sstc timer line | present | absent |
| twin timer interrupts/s: sleep, loop, stage | 0.6, 99.9, 100.0 | 0.4, 100.0, 100.0 |

The twin's rates are equal. So on the twin the kernel takes no extra timer interrupts with Sstc. That is evidence about the
kernel's software only. It says nothing about the silicon's interrupt behaviour.

**Added READ condition for the probe boots.** Each boot must carry exactly 5 `@@IRQ` and 5 `@@IRQSTAT` lines. A boot
without them answers nothing, and is NO READING.

**Rules out, from the rtl lane's simulation (its sstc-lag.S, with the predictions written before the run).** A spurious
S-timer interrupt from STIP's ~3-cycle lag after a stimecmp write does not occur:
- 14 arms (csrsi SIE or sret, k = 0-8 instructions after csrs sie.STIE + csrw stimecmp) took 0 interrupts, on both
  eb0eed044 and c2733742c.
- The controls fired.
- The lag affects only a wfi that comes straight after the write, and Linux 6.1's idle path does not do that.

## Amendment 4 (runtime lane, 2026-12-02): the sstcf and IRQ readings; an HPM probe of the TWC, before its twin read and any boot

**sstcf, read in full** (all 6 boots READ, grade PASS, config checks held). On g1b, (c) against (b):

| stage | (b), s | (c), s | (c)/(b) − 1 |
|---|---|---|---|
| lbm | 1,005.05 | 991.61 | −1.34 % |
| nab | 721.16 | 711.46 | −1.35 % |
| xz | 4,648.29 | 4,584.03 | −1.38 % |
| mcf | 6,297.11 | 6,199.39 | −1.55 % |

Captures: 05 (b) CF-B5TL1-g1b 9f72dd010ddafbcb; 06 (c) CFs-g1b 77bf09eb814e714e.

- **F2 holds on the four g1b stages,** each faster by more than its upper bound. It misses on perlbench (+3.0 %, Amendment 2).

**The IRQ session irq-b3-20261202T0633** (board 3, eb0eed044): both boots READ with 5+5 probe lines.

| | IRQb (b), 7cd8077ba1c05ff6 | IRQc (c), 44df21d0c67160ad |
|---|---|---|
| perlbench, s | 276.29 | 283.02 (+2.44 %) |
| timer interrupts/s during the stage | 99.58 | 99.58 |
| all interrupts/s, stage | 108.97 | 108.92 |
| context switches/s, stage | 18.29 | 18.10 |
| shell loop (200,000 iterations), s | 431.7 | 425.6 (−1.4 %) |

- **Q1 does not hold and Q2 does:** the interrupt count is equal, so the perlbench cost is not extra interrupts.
- **Q3 holds:** perlbench repeats within 0.31 % in (b) and 0.24 % in (c).
- **The slowdown is perlbench-only.** The shell loop and the four g1b stages are faster in (c).

**The candidate (rtl lane), not a finding.** On Full only, the tag-word cache (TWC, wt_axi_adapter.sv:175-189) is
physically indexed: direct mapped, 256 entries of 128 B of data, on pages marked in the tag-page bitmap. L1 I$/D$ (4 KiB
per way), BTB and BHT see only VAs, and VAs are identical in (b) and (c). If perl's physical pages land differently,
Full can pay and Plain cannot.

**The probe.** It is built by sstcexp/hpm/build-hpm.sh.
- **Firmware.** A clone of sbi-keep 25b14da6 plus sbi-hpm-apply.py (in this kit). On the cold boot path after
  sbi_pmu_init it sets:
  - mhpmevent3..8 = 24, 25, 26, 27, 28, 2: tag read issued, marked-page load freed by the TWC, tag write issued, page
    fill started, cycles in a tag phase, L1D miss. These are eb0eed044 perf_counters.sv codes, as quoted by the rtl
    lane.
  - mcountinhibit[3..8] cleared, and scounteren[3..8] set.

  One console line, `HPMFW ev=… inh=… scen=… trap=…`, reads them back.
- **Reader.** /hpmread (hpmread.c in this kit) is a static U-mode program that prints
  `@@HPM <label> cycle instret h3..h8`.
- **Overlay.** The IRQ probe's, with /hpmread snapshots:
  - around a 280 s sleep, as background: the counters count in every mode, so (b)'s M-mode set_timer path adds to them;
  - after a 50,000-iteration shell loop;
  - around the perlbench stage.
- **Three images, differing only in the DTB:**

| image | DTB riscv,isa | the kernel's timer |
|---|---|---|
| HPMb | rv64imafdc (3,518 B) | SBI set_timer |
| HPMc | rv64imafdc_sstc (3,522 B) | csrw stimecmp |
| HPMx | rv64imafdc_xpad (3,522 B; 4 bytes differ from HPMc's DTB, the letters) | SBI set_timer |

HPMx keeps (b)'s timer path in a DTB of (c)'s length and layout. If physical placement follows the DTB's length, HPMx
places like HPMc and times like (b)'s timer.

**Twin (before any boot).** HPMc with sstc on and HPMb with sstc off, on a generic build of the same firmware clone.
Required:
- QSTEP-END rc=0 and grade v2 PASS;
- 5 `@@HPM` lines and the HPMFW line present.

On QEMU the counter values carry no meaning. This is read into the next amendment, with the image hashes.

**The boots (proposed):** on eb0eed044 in one session: HPMb, HPMc, HPMx, then the flash back to b42c8c644. HPMx goes
last, because its DTB has not booted on silicon. The read gate is the IRQ session's, with 5 `@@HPM` lines and the
HPMFW line in place of the IRQ line counts.

**Reading.** For each image, take the perlbench stage's counter deltas minus the 280 s sleep's deltas scaled to the
stage's cycles. Compare HPMc with HPMb, and HPMx with both.

**Predictions (before any reading), no band:**
- **H1, TWC.** If perl's tag counts (24-28) or L1D misses differ between HPMb and HPMc by at least 5 % after
  background, the slowdown runs through the tag path.
  - If HPMx's counts and time then match HPMc's, it follows the DTB's layout (physical placement).
  - If they match HPMb's, it follows the timer path.
- **H2, not the tag path.** If the counts agree within 2 %, the TWC is ruled out. The cost is then elsewhere: a stall
  these events do not count.
- **H3.** perlbench repeats HPMb ≈ (b) and HPMc ≈ (c) within 0.5 %, so the probe does not perturb the stage.

## Amendment 5 (runtime lane, 2026-12-02): the HPM probe's images and twin read; before any boot

| image | sha256 | bytes |
|---|---|---|
| HPMb-g4mk | ec12b7dda8e0e4a3184193fcc905ae22e6fbfdebd8cd610cf0692b838900b946 | 19,565,064 |
| HPMc-g4mk | 632e2cfae7c20f5600df7226607496679095c46ab7f1d41427ca36b67f582365 | 19,565,064 |
| HPMx-g4mk | 3ea4fb4ffd53867cc124ba4a85b0882591f3b734141a2a2c7981247832535e16 | 19,565,064 |

Each payload carries one HPMFW string and its own isa string: rv64imafdc, rv64imafdc_sstc or rv64imafdc_xpad.

**Twin: PASS, as required.** sstcexp/hpm/twin-hpm.sh ran HPMc (sstc on) and HPMb (sstc off) on a generic build of the
same firmware clone, without FW_FAST_RDTIME as the campaign twin's firmware.

| | HPMc (sstc on) | HPMb (sstc off) |
|---|---|---|
| firmware line | `HPMFW ev=24,25,26,27,28,2 inh=0xfffffe00 scen=0x1ff trap=0` | the same |
| OpenSBI extension line | time,sstc | time |
| kernel Sstc timer line | present | absent |
| QSTEP-END | rc=0 | rc=0 |
| grade-spec-chain-v2, g4mkroot | PASS, done=yes | PASS, done=yes |
| `@@HPM` lines | 5 | 5 |

- **The read-back is as intended.** inh = 0xfffffe00 is stock's 0xfffffff8 with bits 3-8 cleared; scen = 0x1ff is stock's
  7 with bits 3-8 set.
- **U-mode reads of hpmcounter3..8 do not trap.**
- **QEMU's counter values carry no meaning** (h3 reads all ones and h4-h7 read 0), as Amendment 4 said.
- **HPMx's DTB cannot be twinned:** the twin uses QEMU's own device tree. It boots last on silicon for that reason.

**Read gate additions (board lane's orch-hpm.sh):**
- the firmware line exactly as above, with trap=0;
- exactly 5 `@@HPM` lines.

ADV/FROZEN per counter is logged for information and does not gate. HPMx gets one re-run on an infrastructure VOID; any
other non-READ is kept as a reading.

## Amendment 6 (runtime lane, 2026-12-02): HPM pass A read on HPMb and HPMc (H2); pass B pre-registered, its images and twin read; before any pass-B boot

**Pass A** ran as session hpm-b1-20261202T1431 on board 1, eb0eed044. HPMb and HPMc both READ, with the gate's
inh/scen bits correct. HPMx was still running when this was written and goes into the RESULTS.

| perl stage, net of the sleep background | HPMb (0d2f2587cc0f0692) | HPMc (3b212c0a646b7dde) | (c)/(b) − 1 |
|---|---|---|---|
| perlbench (uptime), s | 276.10 | 282.37 | +2.27 % |
| stage cycles | 11,793,831,609 | 11,857,870,232 | +0.54 % |
| instret | 4,828,963,981 | 4,809,227,189 | −0.41 % |
| ev28 cycles in a tag phase | 536,935,231 | 544,285,323 | +1.37 % |
| ev26 tag writes | 49,753,463 | 49,788,245 | +0.07 % |
| ev25 TWC-freed loads | 456,786 | 551,139 | +20.66 % |
| ev24 tag reads | 2,324 | 2,514 | +8.18 % |
| ev27 page fills | 144 | 146 | +1.39 % |
| ev2 L1D misses | 27,353,541 | 26,371,011 | −3.59 % |

- **Cycles track uptime in both images** (24.89 MHz over the stage, 24.82 over the sleep), so the uptime slowdown is
  not a clock artefact.
- **The post-perl part of the stage** (the output dump) is 3.4 s faster in (c), so perl itself pays about +150 M
  cycles.
- **H2 holds for the tag path.** ev28 grows by 7.4 M cycles, about 5 % of that, and the tag counts agree within 1.4 %.
  ev24 and ev25 move more, but they are small absolute counts.
- **Ruled out by arithmetic, from the rtl lane's source reading.** An interrupted L3 CREVOKE resumes at its next chunk
  (capstone_sublet_life.sv:785-860), so a restart costs ≤ ~750 cycles. Covering +150 M over ~27,600 perl ticks would
  need ~5,400 cycles per tick.

**Pass B: the same overlay and DTBs.**
- **Firmware.** sbi-hpm-apply.py now takes the event list as an optional second argument; with none it applies pass A's
  list unchanged (a diff against pass A's patched file is empty). Pass B is applied on a fresh clone of sbi-keep
  25b14da6, sbi-hpmB, with mhpmevent3..8 = 23, 29, 30, 1, 3, 4:
  - 23: R-43 replays, which include PARTIAL CREVOKE restarts;
  - 29: lifetime-table walk started (record-TLB miss);
  - 30: cycles in a lifetime-table walk;
  - 1, 3, 4: L1I, ITLB and DTLB misses.

| image | sha256 | bytes |
|---|---|---|
| HPMBb-g4mk | c960f73a05f38794547de93add62bb878a90c9869a31c0efa99967f177bf12a9 | 19,565,064 |
| HPMBc-g4mk | af66da5b00681a34aed06b03efed64e5e4b3c380772ab845192ae6548348df63 | 19,565,064 |

**Twin: PASS.** HPMBc (sstc on) and HPMBb (sstc off) on a generic build of sbi-hpmB:
- `HPMFW ev=23,29,30,1,3,4 inh=0xfffffe00 scen=0x1ff trap=0`;
- 5 `@@HPM` lines;
- QSTEP-END rc=0 and grade v2 PASS on both;
- the kernel Sstc line in HPMBc only.

**The boots (proposed):** on eb0eed044, HPMBb then HPMBc, then the flash back. The gate is pass A's, with ev=23,29,30,1,3,4
in the firmware line.

**Predictions, no band.** The target is the +150 M cycles perl pays in (c):
- **B1.** If ev30 (walk cycles) grows by at least 75 M, half the gap, record-TLB walks are the named candidate.
- **B2.** If ITLB plus DTLB misses (ev3 + ev4) grow by at least 0.5 M, at the order of 100+ cycles per walk, page-table
  walks are the named candidate. If L1I misses (ev1) grow by at least 3 M, at about 25-50 cycles each, the I-cache is.
- **B3.** If ev23 grows by at least 3 M, replays are the named candidate.
- **B4.** If none of B1-B3 fires, the gap stays unattributed by the 11 events tried, and is reported as that.

## Amendment 7 (runtime lane, 2026-12-02): the heartbeat split (pass C), splitting the stage window at perl; before any boot

The claim-auditor pass on the RESULTS (453053ac1d77) found that pass B's counter window is the whole perlbench stage:
setup, perl, and ~180 s of run.sh's per-file `sha256sum` loop. So its +12.7 % ITLB/L1I is not attributed to perl. This
pass splits that window without touching run.sh.

- **Overlay.** Pass A/B's, with one change in /init (hbprobe-init in this kit). The 120 s heartbeat loop also runs
  `/hpmread hb-<uptime>`.
  - On silicon its ticks fall at about 155 + 120 k s. So about two fall inside perl ([~447, ~727]) and two inside the
    hash loop ([~727, ~906]).
  - The 5 named snapshots are unchanged.
- **Firmware.** Pass B's (sbi-hpmB: events 23, 29, 30, 1, 3, 4).
- **Images,** differing only in the DTB:

| image | sha256 | bytes |
|---|---|---|
| HPMCb-g4mk | 58650ddedddc1e54f7de364e9203cadbde28dc9128571ba32b1d70afbf779f93 | 19,565,064 |
| HPMCc-g4mk | f1b53a858731d7a7a4cb6dff1496bd7184c96e0523e73277990cf53b5a6ccdac | 19,565,064 |

**Twin: PASS.** It ran sstcexp/hpm/twin-hpmC.sh with INIT pointed at this overlay's init. A first twin run had pointed
INIT at pass B's init and showed 0 heartbeat lines; it is void, and it was caught by that count.
- Both images: `HPMFW ev=23,29,30,1,3,4 … trap=0`, 5 named `@@HPM` lines, 2 `@@HPM hb-` lines (QEMU's run is short),
  QSTEP-END rc=0, grade v2 PASS.
- The Sstc line appears in HPMCc only.

**Reader.** hb-split.py (in this kit). A window between consecutive heartbeats reads as PERL if both lie in perl's
[up0, up1], and as HASH if both lie in [up1, the stage's end]. It exits 1 without a PERL and a HASH window. On pass B's
captures, which have no heartbeat lines, it exits 1 (the negative control).

**The boots (proposed):** on eb0eed044, HPMCb, HPMCc, HPMCb, HPMCc, then the flash back. That gives N = 2 per
configuration and the same-configuration noise.
- The gate is pass B's: the firmware line with trap=0 and bits 3-8; exactly 5 named `@@HPM` lines; at least 5
  `@@HPM hb-` lines.
- A boot whose reader finds no PERL or no HASH window is NO READING.

**Predictions (before any reading):**
- **C1.** If ITLB misses per second in the PERL window are higher in (c) on both pairs, and the b-to-c difference
  exceeds both same-configuration differences, the stage's ITLB rise is perl's. Likewise for L1I.
- **C2.** Read with C1: if the HASH window reads (c) ≤ (b), the hash loop does not carry the rise.
- **C3.** If the PERL-window differences lie within the same-configuration noise, the rise is not shown to be perl's,
  and perl's slowdown stays unattributed by every event tried.
- No band on the size.

## Amendment 8 (runtime lane, 2026-12-02): pass C read (C1 holds for L1I, C2 holds); pass C's grading defect; pass D pre-registered with its images and twin; before any pass-D boot

**Pass C** ran as hpmC-b2-20261202T1847 on board 2 (eb0eed044): 4 of 4 boots READ, every gate held, 7 heartbeats each.
The PERL window (518-639 s) lies inside perl's up0..up1 in every boot.

| boot (uart sha16) | perlbench, s | PERL L1I/s | PERL ITLB/s | PERL IPC | HASH L1I/s | HASH ITLB/s |
|---|---|---|---|---|---|---|
| 01 HPMCb (10de37047414f765) | 275.45 | 77,082 | 92,072 | 0.4606 | 215,649 | 2,251 |
| 02 HPMCc (8a8e66d4d55d13…) | 283.67 | 116,167 | 95,061 | 0.4456 | 208,571 | 1,620 |
| 03 HPMCb (be41d7cc6fab3a…) | 274.28 | 67,503 | 86,595 | 0.4616 | 216,200 | 2,236 |
| 04 HPMCc | 283.28 | 102,742 | 100,314 | 0.4491 | 208,824 | 1,607 |

- **C1 holds for L1I.** (c) exceeds (b) in both pairs, by +39.1 k/s and +35.2 k/s. That is more than either
  same-configuration difference: 9.6 k/s for (b) and 13.4 k/s for (c). In means the rise is +51 %.
- **ITLB reads +9 % in means.** But pair 1's difference (+3.0 k/s) is below the (b) noise (5.5 k/s), so C1 is not met
  pairwise for ITLB.
- **IPC in the PERL window is −3.0 % in means,** matching perlbench's +3.1 %.
- **C2 holds.** The HASH window reads (c) below (b): L1I −3.4 % and ITLB −28 %.
- **What ev1 counts (rtl lane, cva6_icache.sv:345-347):** one per fill request, wrong-path fetches included. So the rise
  is in fill requests, not shown to be demand misses.
- **Ruled out from source by the rtl lane** (csr_regfile.sv:1856-1859; cva6_icache.sv:239): a stimecmp write flushes
  nothing, and nothing on the S-timer path invalidates the I$ or ITLB. The I$ set index is VA[11:4], inside the page
  offset (16 B lines, 256 sets, 8 ways), so physical placement cannot move a line's set.

**Pass C's grading defect (runtime lane's).**
- Heartbeat lines landed inside the SPEC-HASH block, and grade v2 read the stage as NO READING on the raw captures. The
  QEMU twin had been too short to place a heartbeat there.
- A copy with exactly the `@@HPM hb-` lines removed grades PASS on boot 01, reproduced by the board lane. The raw
  capture remains NO READING, as a control.
- Timing and counters are unaffected.

**Pass D** prints the heartbeat line as `TRAPTEST: @@HPM hb-…` (hbprobeD-init). grade v2 removes TRAPTEST lines inside
in-band blocks.
- Checked on pass C boot 01's capture: with its 7 heartbeat lines given that prefix, grade v2 reads PASS (4 interleaved
  lines removed), and hb-split.py still reads both windows.
- **Firmware.** A clone of sbi-keep 25b14da6, sbi-hpmD, with mhpmevent3..8 = 16, 10, 15, 1, 3, 19 (perf_counters.sv
  codes per the rtl lane):
  - 16: L1I accesses;
  - 10: branch mispredicts;
  - 15: fetch-empty cycles;
  - 1: L1I fill requests;
  - 3: ITLB misses;
  - 19: ITLB flush by sfence.vma only.

| image | sha256 | bytes |
|---|---|---|
| HPMDb-g4mk | c438fc5e5720e25f8f73d07bbe37482506c874253600d4ad7082edd4c166ba80 | 19,565,064 |
| HPMDc-g4mk | 74f5061cc5f7ab8095a235867cd35189be93525bf58a7d255a1c501ab6969e21 | 19,565,064 |

**Twin: PASS** on both, with INIT at this overlay's init:
- `HPMFW ev=16,10,15,1,3,19 … trap=0`;
- 5 named `@@HPM` lines and 2 `TRAPTEST: @@HPM hb-` lines;
- grade v2 PASS;
- the Sstc line in HPMDc only.

**The boots (proposed):** HPMDb, HPMDc, HPMDb, HPMDc on eb0eed044, then the flash back. The gate is pass C's, with the
event list above and the heartbeat count over `@@HPM hb-` anywhere in a line.

**Predictions, PERL window, read pairwise against the same-configuration differences:**
- **D1, wrong path.** If mispredicts (ev10) rise in (c) and L1I accesses (ev16) do not, the extra fill requests are
  speculative: perl's branch prediction is worse in (c).
- **D2, demand.** If L1I accesses rise with the fills, and mispredicts do not, perl's own fetch stream or the code
  interleaved per tick changed.
- **D3.** Fetch-empty cycles (ev15) rising by about the +170 M-cycle gap scaled to the window (about 75 M per 121 s
  window) would show the front end carries the gap.
- ev19 should read about the same in both: sfence.vma does not sit on the timer path.

## Amendment 9 (runtime lane, 2026-12-03): pass E, an interrupt bracket inside the kernel; before any boot of it

**Why.** Passes C and D place (c)'s extra L1I misses inside perl's window: +3.4/ki, about +38,000/s, or about +380 per
interrupt at perl's ~105 interrupts/s (RESULTS item 9). Two things are already excluded:
- the core's re-arm path (the rtl lane's sim, sstci 4a07156ae and d9d8ea9eb: on capability code the per-tick flush
  makes (b) miss MORE, not (c));
- the kernel's tick path in the pre-perl shell loop, where (c) takes fewer misses.

What is left is to split perl's window into the time spent handling interrupts and the rest.

**Instrument.** The pass D kernel (trapk/fpga-final) plus irqb-kernel.diff:
- entry.S's interrupt dispatch calls irqhpm_handle_arch_irq, which brackets generic_handle_arch_irq with reads of
  cycle, instret and hpmcounter3..8. The bracket includes irq_exit's softirq work, and in (b) the SBI set_timer M round
  trip.
- The deltas are summed. /proc/interrupts prints them as one `IRQHPM n= cyc= ins= h3..h8` line.
- irqbprobe-init is pass D's init with that line printed beside every named snapshot and every heartbeat. The
  heartbeat line keeps the `TRAPTEST: ` prefix.
- Firmware: sbi-hpmD's, with events 16,10,15,1,3,19 on hpmcounter3..8, so ev1 (L1I misses) is h6. DTBs as pass D.

| image | sha256 | bytes |
|---|---|---|
| IRQBb-g4mk | 2d071d72d148f160d2225aa7ee70d0a081146db1d5d237aebd2d2fbb7d0d98c7 | 19,565,064 |
| IRQBc-g4mk | 1f6b6337526da39d88bd61da7386ae65fdb75f3997cc192a5ebebe27b5bf4df3 | 19,565,064 |

**Twin** (qemu-crv, run-trap-q-long.sh, pass D's generic firmware): both grade PASS. Each prints 5 named and 2
heartbeat IRQHPM lines; n, cyc and ins grow monotonically (IRQBc: n 207 → 8,371 over the run). QEMU's hpmcounters
read 0 except h6, so the twin checks the plumbing and not the counts.

**Session.** On eb0eed044, as pass D: IRQBb, IRQBc, IRQBb, IRQBc. Flash, then flash back to b42c8c644. Pass D's gates
apply, plus: every boot prints the 5 named IRQHPM lines, with n increasing.

**Readings.** Over the heartbeat window wholly inside perl, the same window as passes C and D:
- the IRQ deltas (ΔIRQHPM) per interrupt;
- the user-plus-other share, which is the /hpmread delta minus the IRQ delta.

**Predictions:**
- **E0.** (c) − (b) in total L1I misses over the window repeats pass D's: +2.5 to +4.5/ki.
- **E1, the kernel path carries it.** (c) − (b) in L1I misses per interrupt is at least +200, and the outside-IRQ
  share does not grow by more than a third of the total excess.
- **E2, it lies outside the handler.** (c) − (b) per interrupt is under +50 (it may be negative: (b)'s bracket also
  holds the firmware's fetches), and the outside-IRQ share carries at least two thirds of the excess.
- Whichever of E1 and E2 holds, the RESULTS states it. If neither holds, the split is reported as read.
