# b5b2-tlbhpm-2027-01-01: TLB and front-end counters on Optimized, kernel time per stage, and the call-graph order on gcc (PREREG)

Runtime lane, 2027-01-01. Written and pushed before any boot. Asked by the lead on 2027-01-01: look for further performance levers
beyond Optimized (Dec 11), tested on SPEC test.

## Why

- **The instruction TLB has 16 entries on both arms** (`InstrTlbEntries = 16`, `DataTlbEntries = 64`, `UseSharedTlb = 0` in the config
  package at e4040462f). Full's code is larger than Plain's. On the twin, a 16-entry ITLB has a capacity cliff on perl at 16-17 hot
  pages (hot-text-order, 73822829f95f). Full's ITLB misses were read once, on perl makerand on an earlier seal (sstc-full).
  They were never read on the nb seals: the nbhpm Full event set had no TLB event.
- **perl's full test has no counter reading on any arm.** In the vkc boots on board 1, test.pl takes 98 % of it and reads 11,140.7 s on
  Full against 8,830.5 s on Plain (1.262); makerand reads 247.8 against 222.7 (1.113). On Full the tick log puts about 10 % of test.pl's
  cycles in the kernel. Plain's share was never read.
- **imagick** costs +13.1 % on the test input (10.7 s against 9.5 s) and +3.5 % on train (about 8 h), so part of the test cost may be fixed.
- **The call-graph function order (LFC)** passed its four twin gates on gcc train01 (-0.592 % instructions, -23 % modelled ITLB misses
  against LPF) and was never timed.

## Questions

- **Q1.** ITLB and DTLB misses, mispredicts and fetch-empty cycles per stage, Full against Plain.
- **Q2.** Kernel time, forks and page faults per stage, Full against Plain, from `/proc/stat` and `/proc/vmstat`.
- **Q3.** r = LFC / LPF on gcc train01 on silicon.
- **Q4.** Tag-phase and record-walk cycles of the perl full test on Full.

## Configuration

- **Seals:** Full vc4k e4040462f, Plain nb-plain 02aef4d75, both as in the Optimized campaign (b5b2-vkc-2026-12-10).
- **Images.** TLBF-* and TAGF-ft are the campaign's CF-SC-LPF-* overlays; TLBP-* are its PLM-SC-* overlays. `build.sh` checks every
  source overlay file by file against the campaign image. It then changes `/init` (nbhpm's `patch-init.py`, and `patch-pstat.py` for the
  `/pstat` lines outside the counter window) and adds `/hpmread` (the sstc-full binary) and `/pstat`.
- **Firmware:** sbi-keep 25b14da6 with the sstc-full kit's HPM patch and these events:

| set | mhpmevent3..8 | meaning |
|---|---|---|
| TLB (F and P) | 1, 2, 3, 4, 10, 15 | L1I miss, L1D miss, ITLB miss, DTLB miss, mispredict, fetch-empty cycle |
| TAG (F, full test) | 2, 22, 24, 28, 30, 31 | L1D miss, issue stall, tag read, tag-phase cycle, table-walk cycle, record access |

- CF-SC-LPF-gtr and CF-SC-LFC-gtr are the compiler lane's (`SC-PAYLOADS.txt`). They differ in one of 15 overlay members, gcc's native.

| image | sha256 | bytes |
|---|---|---|
| TLBF-g4mk | 90d92a82f0f85ec9aecda0380911c631c204a6a6720aad5514129db1f43d466a | 19565064 |
| TLBF-ft | f66efc895d0b3aedb58912e7d4b1158c33bc3d349963f1e439f13f4a7874c45f | 21662216 |
| TLBF-gtr | 409dccdcdbba15d29cdbe85cabed2e911be93d8918e3d7091f671b7336711fcd | 21662216 |
| TLBF-g2i | 8578e68ccc37e2536adec995e564d03a2fb1a63a67128c658fc6cb18d8c11b2c | 17467912 |
| TLBF-g1b | 0b8bf67a693e17457342a036dea5afa1b5aba5220c9d9da2f1334f8d48f477e9 | 19565064 |
| TLBP-g4mk | d76452a561e933c6cc2bcb72d54148c04a5d2b75d8589a0041187415d457265e | 19564552 |
| TLBP-ft | 4e9bbc114eb4d9409503172d7904c79a286f5fb85c97b1a1eef8953c4a720e3b | 21661704 |
| TLBP-gtr | 3bd161cbc2882e0cc8b7b003c5dfb9836730258c316854ea39cb9b93568a4738 | 21661704 |
| TLBP-g2i | 195e183690dc8152b0f3632e1df11d3e7de928d0752b3ff7aaa621a84396a2e0 | 17467400 |
| TLBP-g1b | bf750c39ca956a41c7c3ea156e0ec4c1dce63161ec7df118b23f224e3b48c5eb | 19564552 |
| TAGF-ft | 4ee16930a1e9f23d64e0544c80a48e73d4863583cfc8804e8dd646887519425d | 21662216 |
| CF-SC-LPF-gtr | a91a7248f79688fcb3221f9f41ab883142e779a2a21274367ad0f95a66d32121 | 21662216 |
| CF-SC-LFC-gtr | c0283ef6803f6b1ec2efe2d71915554f4a92271234526bbb715796c8ba2a32f7 | 21662216 |

## Sessions (`orch-tlb.sh`, derived from orch-vkc2.sh; one per board)

| board | arm | boots, in order | leaves |
|---|---|---|---|
| 1 | F | TLBF g4mk, ft, gtr, g2i, g1b | b42c8c644 |
| 3 | P | TLBP g4mk, ft, gtr, g2i, g1b | 8db8f9cda |
| 2 | F | LPF, LFC, LFC, LPF, LPF, LFC (gcc train01), then TAGF-ft | 14f2ef81a |

- **Gates, void rules and graders** are the Optimized campaign's: PREREG on the branch, one row per image, the (c) DTB hash, graders at their
  hashes, preflight 18a42a151b49 with C10's size rule, the seal's sha256, the readback before and after, C=ok, the kernel's Sstc line, the
  full test through its read gate. The first boot of a session is its Tier 1.
- **Readers:** hpm-stage.py sha16 de036f63b29c75da (nbhpm's); pstat-read.py sha16 2655e1a7dd2789c6. Either one failing is NO HPM READING; the
  stage's timed grade stands.

## Reading rules

- **Representative:** a counter stage's timed run must lie within 1.5 % of its Optimized mean on the same arm, else it is flagged.
- **An event that reads 0 on every stage of an arm is NOT FIRING,** never zero.
- **The value of a TLB change, before any RTL:** `compare-tlb.py` prints G(c) = R - (Cf - c Mf) / (Cp - c Mp), in points of Full/Plain,
  the change of the ratio if every miss of that TLB cost nothing. The cost c per miss is not measured here. 20 cycles is the value the
  rule uses; 15 and 40 are printed beside it.
  - **Go to a synthesis-only gate** if G(20) is at least 0.5 points on perl full test, gcc or mcf, for the ITLB, the DTLB or both.
  - **Otherwise no build** on this evidence. G is a ceiling for a larger TLB, not a prediction.
- **Kernel time (Q2).** If the extra system time of Full over Plain is at least 10 % of that stage's Full minus Plain time, on the perl full
  test or imagick, the kernel path is the next lever to take apart. Below that, it is closed for that stage.
  - **Check of the sampling:** on the full test, Full's system share from `/proc/stat` is compared with the tick log's 9.8 % (test.pl, kernel cycles).
    A difference above 3 points means the tick sampling does not see protected user mode correctly, and Q2 is not read from it.
- **LFC (Q3).** r is the ratio of the means of three. LFC is a candidate if r <= 0.997, every output PASSes and LFC's spread is at most twice LPF's.
  A Full/Plain claim needs the same order on Plain (PCG), timed in a later amendment.

## Predictions (before any boot)

| quantity | prediction | basis |
|---|---|---|
| ITLB misses per 1,000 instructions, gcc, Full | above Plain's 3.66 | larger code |
| ITLB F/P, gcc | [1.0, 1.6] | twin model 3.02 against 2.56 per 1,000 |
| DTLB F/P, mcf | [1.5, 1.9] | the +Spatial census on nb (430 M against 250 to 290 M) |
| ITLB F/P, perl full test | above 1.0 (a guess) | none measured |
| system-time difference, perl full test | no band | none measured |
| r, LFC / LPF | [0.990, 0.998] | -0.592 % instructions; on gcc about 91 % of LPF's instruction cut showed as time (parg) |
| every output | PASS | same natives as the campaign, LFC SAME on the twin |

## Does not establish

- The cost of one TLB miss; whether a bigger TLB closes timing; its area.
- +Spatial (no arm here). Counters are N = 1 per stage and arm, and each arm runs on one board.
- LFC on any other benchmark, or its Full/Plain.

## Amendment 1 (2027-01-01, before any PCG boot): the same function order on Plain

The compiler lane built PLM-SC-PCG-gtr today: PLM-SC-gtr with only gcc's native replaced by PCG, the same call-graph rule applied to Plain. One
of 15 overlay members differs, and it passes its twin (`lpfkit-sc/SC-PAYLOADS.txt`). On the twin the order saves Plain 0.350 % of instructions.

| image | sha256 | bytes |
|---|---|---|
| PLM-SC-gtr | 4b422f4a418089e5f90a143a7920a9227211885c508be07249344008e6cd68dd | 21661704 |
| PLM-SC-PCG-gtr | b8c56dad6bec46c7b6c9df66cdc7821cde09cc27e54614c95eda3c153fb2d3a2 | 21661704 |

- **Session:** board 3, arm P, after its counter session: PLM, PCG, PCG, PLM, PLM, PCG (gcc train01), leaves 8db8f9cda. `orch-tlb2.sh` is
  `orch-tlb.sh` with these two images; gates, graders and void rules are the same.
- **Reading:** p = PCG / PLM, ratio of the means of three. The order's effect on Full/Plain is q = r / p, each taken within its own board.
  - **The order enters a proposed Optimized configuration, on both arms,** if q <= 0.998, both arms' outputs PASS and both spreads are at most twice
    their control's.
  - Otherwise it stays a gain on both arms with no effect on the ratio, and is reported so.
- **Predictions:** p in [0.993, 0.999]; q in [0.994, 1.001] (the twin's instruction ratio is -0.243 %).

## Amendment 2 (2027-01-01, before any counter boot was read): what ev3 and ev4 count

The rtl lane reports, from source and one simulation reading, that ev4 misses most page walks that loads start. In its directed loop (e4040462f,
4,096 loads over 128 pages) every load walks and ev4 reads 0. Checked at source by this lane (e4040462f):
- `dtlb_miss_o` and `itlb_miss_o` are the walk-start pulse, gated by a live request in that same cycle (`cva6_shared_tlb.sv:233-255`);
- a load that misses enters ABORT_TRANSACTION, which does not raise `translation_req_o` (`load_unit.sv`), so the pulse finds no request;
- ev3 also requires that no data access is live in that cycle (`:233`), so it can miss instruction walks that overlap a load or store.

So, until the rtl lane's store arm and a code arm are read:
- **ev4 is a lower bound, not a walk count, on both arms.** No TLB decision is taken from it, in either direction. Its mcf prediction is withdrawn.
- **ev3 is a lower bound too.** The ITLB rule is applied only if the rtl lane shows in simulation that ev3 counts instruction walks under concurrent
  loads. Otherwise the ITLB question goes to the rtl lane's model, and this kit reports ev3 without a verdict.
- **The cost of a walk** whose page-table entries hit the data cache reads 12.0 cycles in the same simulation. G is printed at 12 as well. The
  rule's c = 20 and its 0.5-point threshold do not change.
- Everything else stands: L1I, L1D, mispredicts, fetch-empty cycles, kernel time, and the gcc order pair.

## Amendment 3 (2027-01-01, after the two g4mk readings and one VOID): a make-up boot for Full's perl full test

- **The VOID:** b1-TLF-20270101 boot 02, TLBF-ft, board 1. Both starts failed (the GDB attach timed out, no banner, no program ran). This is the
  shape of ISSUES I-19, which so far is seen on board 1 only. The session went on to TLBF-gtr.
- **The make-up:** one TLBF-ft boot, same image, same `orch-tlb.sh`, on board 2 after its session b2-LFC-20270101, leaves 14f2ef81a. Board 2 had
  no failed start in the train campaign. Any other boot of this kit that is VOID for two failed starts gets one make-up the same way.
- **The reader:** `compare-tlb.py` crashed on its first real input (integer keyword names) and is fixed; it also prints G at c = 12 (Amendment 2).
  It is not a gate of the sessions. Its arithmetic is unchanged.
- **Seen before this amendment:** perl makerand, Full against Plain: cycles 1.0688, ITLB events 0.816, mispredicts 1.121 (166 M against 148 M),
  fetch-empty cycles 1.135, system time 108.8 s against 104.4 s. No rule or prediction above changes because of them.

## Amendment 4 (2027-01-01, before any make-up boot): board 1 lost four boots to failed starts

- **What happened:** after TLBF-g4mk, every start on board 1 failed: TLBF-ft, -gtr, -g2i and -g1b, two attempts each, eight in a row (15:07Z to
  15:21Z). One timed out on the gdb prompt after `reset halt`, seven on the `gdb_state` event. No banner and no program in any. The flash back
  to b42c8c644 then read back. This is ISSUES I-19's shape, and the longest run of it so far.
- **Deviation:** I-19 says a rerun that also fails stops the session until the board is checked. `orch-tlb.sh` inherits the older rule (stop only on
  the first group) and went on for three more boots. Nothing was read, so no number depends on it.
- **The console host, read-only:** no openocd process left over and no "STILL running" warning in this window; OpenOCD found the JTAG tap and its log
  ends before the hart is examined. The cause is not established.
- **The make-up:** TLBF-gtr, TLBF-g2i and TLBF-g1b on board 1 (TLBF-ft is on board 2, Amendment 3), same images, by `chain-single.sh`: one
  session per boot, each with its own flash, because no start right after a flash has failed on this board so far. The chain stops at the first
  session that does not end clean. If it stops, the remaining boots move to board 2 after TLBF-ft, and board 1 gets no further boot in this kit.

## Amendment 5 (2027-01-02 SGT, after LFC's two failures): LFC crashes on silicon; what traps

- **Read so far:** LPF 1711.05 s, PASS (boot 01). LFC failed twice on the same board and seal: SIGILL at uptime 62.9329 s (boot 02), SIGSEGV at 62.9343 s
  (boot 03). No `sublet: fault` line, so no cause 24-30. The same native passes the compiler lane's twin. **Q3 ends here: LFC is not a candidate,** whatever
  the cause.
- **Diagnosis:** DIAG-LFC-gtr is CF-SC-LFC-gtr's overlay on a copy of the same kernel tree with one change, `diag-trap.patch`: `do_trap` prints cause, pc,
  tval, ra, registers and the 128 bytes around the pc for a protected program. Three boots on board 1 (`orch-diag.sh`, group gtrD), after
  TLBF-gtr. The make-up chain of Amendment 4 is stopped and resumes after them with TLBF-g2i and TLBF-g1b.

| image | sha256 | bytes |
|---|---|---|
| DIAG-LFC-gtr | 66ff87f4b1afe53ce4d2e23c9f21336f6cb725864adbefd83e2b87bea175eec4 | 21662216 |

- **What each reading would mean:**
  - the bytes at pc differ from the ELF's at that address: memory or page-table content is wrong (loader, page cache, a stray store);
  - the bytes match and are a legal instruction: the processor fetched or decoded it wrongly, which points at the RTL;
  - pc is outside the code range: a wild jump; ra and the registers name the caller;
  - the bytes match and are not a legal instruction: control reached data or padding, a software or linker fault.
- **Same pc in all three boots,** or not, is reported as such. A boot that runs to the end and PASSes is also a reading: the crash then depends on the kernel image.
- **PCG on Plain (Amendment 1) still runs.** If it crashes too, the cause is not in the Capstone path.

## Amendment 6 (2027-01-02 SGT, while DIAG-LFC boot 01 runs): board and kernel are separated

- **State:** DIAG-LFC-gtr on board 1 ran past the crash point (uptime 62.93 s) and is still running at about 15 minutes. LFC's two crashes were on
  board 2 with the production kernel. So two things changed at once, the board and the kernel image, and neither is excluded.
- **The change:** both running sessions end after the boot they are in (the orchestrator is stopped, the boot finishes and is graded by its own
  runner). Then, by `orch-diag2.sh`:

| board | boots, in order |
|---|---|
| 1 | LFC (production kernel), LFC, LFFS |
| 2 | LFC (production kernel), DIAG-LFC, DIAG-LFC, LFFS |

- CF-SC-LFFS-gtr is the compiler lane's splitting image: LFC's objects (function sections, unused code dropped) without the call-graph order. Its
  twin passes.

| image | sha256 | bytes |
|---|---|---|
| CF-SC-LFFS-gtr | 63277a1a075510882e4d9ec23f310d4d777009109f3faa96f39004676a82e955 | 21662216 |

- **Reading:**
  - LFC crashes on board 2 and passes on board 1, DIAG-LFC passes on both: the production kernel's image and board 2 are both needed. Report as such.
  - LFC crashes on both boards, DIAG-LFC passes on both: the kernel image decides (physical placement or timing), not the board.
  - LFC crashes only on board 2 and DIAG-LFC crashes there too: board 2. LPF's passes there would then need explaining.
  - LFFS separates function sections from the order on whichever board crashes.
- TAGF-ft and the TLBF-ft make-up on board 2, and TLBF-g2i and TLBF-g1b on board 1, follow these boots.

## Amendment 7 (2027-01-02 SGT): DIAG-LFC passes on board 1; board 1's starts need a real flash

- **DIAG-LFC-gtr, board 1, boot 01: PASS,** 1,692.48 s, one run. No trap line. It is 1.1 % below LPF's 1,711 s, on a different kernel image, so it is not
  a reading of r.
- **b1-X-20270102 stopped** on two failed starts before any program ran. Its flash step found e4040462f already resident and did not program the
  board. So on board 1 tonight: the three starts right after a real flash booted, and all ten starts without one failed.
- **The change:** board 1 continues by `chain-single2.sh`, one boot per session, each starting from b42c8c644, so each programs the board:
  LFC, LFC, LFFS, then TLBF-g2i and TLBF-g1b. It stops at the first failed start after a real flash, and then board 1 gets no further boot here.
  Amendment 4's rule was written for that case, and this stop was not one.

## Amendment 8 (2027-01-02 SGT): is board 2's memory at fault?

**Read so far (LFC's native, same bitstream everywhere):**

| | production kernel | diagnostic kernel |
|---|---|---|
| board 2 | crash 3 of 3 (signals 4, 11, 11; uptime 62.933, 62.934, 62.929 s) | past that point (1 boot, running) |
| board 1 | past that point (1 boot, running) | PASS, 1,692.48 s (1 boot) |

The crash needs board 2 and the production kernel image together. The moment is fixed and the symptom is not. **Hypothesis:** a weak memory cell on
board 2 under the page cache of gcc's text, which the other kernel image puts elsewhere. Not tested yet.

| image | sha256 | bytes |
|---|---|---|
| HASH-LFC-gtr | 9a55a0ebc0021dbb5d5d5f51ac423e0f74f744042f436b085840fb4faa3ef25c | 21662216 |
| MEMT-LFC-gtr | a6cff72c0aa40ffe12dba03e2875ee64571cf1928ee1a01b9412b1a2f65b1ab1 | 21662216 |

- **HASH-LFC-gtr:** the production kernel tree and LFC's overlay. /init also prints the native's sha256 eight times before the stage and eight times
  after it (`init-hash.diff`). The true value is d8f3326d52df386b....
- **MEMT-LFC-gtr:** the diagnostic tree with CONFIG_MEMTEST and `memtest=17`: Linux writes and reads 17 patterns over all free memory before it
  starts, and prints each bad address. Then the same /init and stage.
- **Run:** board 2, after the boot in progress: gtrH, gtrM, then LFFS and DIAG-LFC (`orch-diag3.sh`). Board 1's chain goes on unchanged.
- **Reading:**
  - a wrong hash, in any of the sixteen: the file's memory is corrupt on board 2. The hypothesis holds. Every correct-output run stands on its own
    output check, and **board 2 gives no further timing** until the address is known and avoided;
  - `bad mem addr` lines: the same, with the address;
  - all hashes right and the stage still crashes, and no bad address: memory is not shown to be at fault, and the RTL question reopens;
  - all hashes right and the stage passes: the /init change moved the placement; no reading, and the memory test decides.
- A clean memory test does not exclude a cell that fails only under another pattern, temperature or access rate.

## Amendment 9 (2027-01-02 SGT): memory reads clean; the same image, printing its registers

- **Read:** board 2's memory test found no bad address: 17 patterns over 0x822011ce-0xac000000 and the free fragments above 0xbc000000. Not covered:
  the kernel image below that, and the 256 MiB CMA area at 0xac000000. HASH-LFC on board 2: sixteen right hashes of sixteen, and the stage passed
  (1,693.54 s). **The weak-cell hypothesis is not supported.** The crash is not explained.
- **Also read:** LFC with the production kernel on board 1, two boots, both PASS: 1,692.04 and 1,692.21 s. DIAG-LFC on board 2: PASS, 1,693.53 s. LFFS on
  board 1: PASS, 1,709.37 s. So where it runs, LFC is 1.1 % faster than LPF, and the call-graph order, not the function sections, gives it.
- **PRNT-LFC-gtr:** LFC's production payload with 12 code bytes and one format string of `handle_signal` replaced in place (`patch-print.py`). Same size,
  nothing moved. The kill message prints pt_regs: epc, ra, sp, gp, tp, t0-t2; status, tval, cause; a0-a7.

| image | sha256 | bytes |
|---|---|---|
| PRNT-LFC-gtr | 32c1389fffb2d06eb5f4d0fe9c1d56ac6ab658d647192e46b26eb2d97f6bef14 | 21662216 |

- **Run:** board 2, after the boot in progress: PRNT, LFC, PRNT (`orch-diag4.sh`). The LFFS and DIAG boots of Amendment 8 are dropped there. Then the
  TLBF-ft make-up of Amendment 3.
- **Reading:** a crash gives pc, tval and cause, which decide the next step. If all three boots pass, the crash no longer reproduces on board 2 with
  the image that failed three times of three; it is then reported as unexplained, and every LFC or function-order result carries that note.
- **Q3 again:** Amendment 5 closed LFC as a lever because of the crash. It may be reopened only by an explanation of the crash that does not involve LFC or
  the seal, and by the Plain half of the pair (Amendment 1).
