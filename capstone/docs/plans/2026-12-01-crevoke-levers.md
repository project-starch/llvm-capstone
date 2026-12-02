# CREVOKE cost levers on Line B: pre-registration of the directed sims (rtl lane, 2026-12-01)

*Asked by the lead through the runtime lane: try each lever that could bring Line B's CREVOKE (70-71 cycles per node
contiguous, 107-108 scattered on b42c8c644; dev a0c33d16b2a3) toward P1's 32/39, MEASURE each, report a null as a
null. Sims first, on b42c8c644's crevcost arms (capstone-ariane b5b2-crevcost 9c8cff3c2); then ONE experimental
bitstream batching the levers that pay, and a short bare board session. It is an experiment: b42c8c644 stays the
campaign seal unless the lead decides otherwise after the numbers. Written before the readings it predicts.*

## The instrument

- Worktree s2pre-wt: RTL b42c8c644 (core/ clean except the two submodule symlinks), tests = 9c8cff3c2 byte for byte
  (b5b2-crevcost.S 0980ba6003bd9dc4, testlist_b5b2.yaml 521cda34342c7868). Memory delay 12, SUP_TRACE, a forced model
  rebuild per define set (work-ver removed in the container before each).
- Per arm, n = N + 1: cycles (p2), record-table walks (HPM 29, a record-TLB miss), record accesses (HPM 31), L1D misses
  (HPM 2), and from the SLU trace in the .log.iss the forward-scan phase (from the previous operation's answer to the
  CREVOKE's first record write: the scan writes nothing) against the release phase (scripted: scratchpad
  scanphase.py, which exits 1 when it finds no CREVOKE).
- **Sim cycles are not silicon cycles** (c10k reads 161 per node in sim at memory delay 12, against 70 at 100k on
  silicon). The structural counts (accesses, walks, L1D misses per node) are the predictions that carry to silicon;
  the cycle predictions are relative to the sim baseline at the same N.

Baseline, KCHUNK 64 (in-tree sims of 2026-11-28, .sup/cc3; rerun in this sweep as kc64): c10k 161.3 cycles per node,
s10k 206.8; accesses 4.08 per node both; scattered walks about 3.0 per node; forward scan 494,980 of 1,613,306 cycles
(c10k) and 551,060 of 2,067,775 (s10k), about 30 % and 27 %.

## Where the cost is (the model the levers act on)

- 4.08 accesses per node = the forward scan's read, the chunk check's read, the release's write, plus about 0.08 of
  per-chunk overhead (p, the header, the splice) at 64 records a chunk; about 5 accesses per chunk.
- The forward scan over a run larger than the L1D evicts it, so the backward pass misses again: about 2 L1D misses per
  node (silicon c100k: 1.98).
- Scattered (one record per page in a cycle of P pages): the record TLB has 16 entries, replaced ROUND-ROBIN
  (ex_stage.sv :2218, pw_tlb_rr_q :2245). A chunk's check pass touches KCHUNK member pages plus p's page; the release
  pass then revisits the members in the same order. If KCHUNK + 1 > 16 the round-robin evicts each entry just before
  its reuse and every release write misses (the cyclic-access cliff); if KCHUNK + 1 <= 16 the release writes hit.
- So the walks per scattered node are: forward scan 1 + check 1 + release (1 above the cliff, about 0 below it).

## The levers, the arms, and the predictions

Arms per lever: c1k, s1k, c10k, s10k (100k only for the final combined candidate: about 2 h per arm in sim). Every
lever must leave the crevcost vector's E positions unchanged (cause 0, the three ids, dead-o 0x19, one M trap) except
where a lever changes the release ORDER, stated below; P pairs (timer arm checksum = its twin) must hold.

**L1, KCHUNK** (define SL_SIM_KCHUNK; no RTL edit).
- K = 64, 32, 16 were launched at 03:57Z. The prediction sent to runtime before launch was "KCHUNK 16: scattered walks
  3 -> 2 per node, about -12 cycles per node on silicon". REVISED here at 04:05Z, before any reading, after reading the
  round-robin replacement: K16 has 17 pages per chunk cycle, above the cliff.
- K64 and K32: scattered walks 2.9-3.1 per node; contiguous walks under 0.02 per node.
- K16: scattered walks 2.9-3.1 per node (the cliff: no gain).
- K15 and K8 (added): scattered walks 1.9-2.3 per node; sim cycles per node 5-10 % below K64's.
- Accesses per node rise as chunks shrink, about 4 + 5/K: K32 4.16, K16 4.31, K15 4.33, K8 4.6 (each +-0.05).
- Contiguous cycles per node within +-3 % of K64 at K32 and K16, and up to +6 % at K8 (the extra accesses).
- Forward-scan phase unchanged (+-1 %) at every K: KCHUNK does not touch the scan.

**L2, a larger record TLB** (a sim define on PwTlbN, default 16; an RTL edit on a lever branch).
- PwTlbN 64 with K64: 65 pages a chunk, the cliff again: scattered walks 2.9-3.1. With K48 (or PwTlbN 128 with K64):
  1.9-2.3. The forward scan still misses every scattered record, so no TLB size takes a scattered run below about 2
  walks per node while the run is far larger than the TLB. CORRECTED here: the message to runtime said "TLB >= 64
  takes scattered walks 3 -> about 1"; that ignored the forward scan's own miss.
- So L2 buys the same as L1 below the cliff (about one walk per scattered node) and costs a wider fully associative
  compare (a synthesis-only gate if it goes to a bitstream). L1 at K15 is the cheaper form of the same gain.

**L3, one pass: forward check and release per chunk, no forward scan** (an RTL change in capstone_sublet_life.sv).
- The form: from the operand, read up to KCHUNK records forward checking each (live, deeper than the operand, prev
  names the previous), then release them (writes), splice the operand to the first record after the chunk, and stop
  with PARTIAL if an interrupt is pending; the run ends at the first record not deeper than the operand.
- Restart validity: a stop leaves the operand followed by the rest of its run, a valid shorter run; the re-executed
  CREVOKE starts from the operand and its first record is the next chunk's, so no scan and no saved position is needed.
  The first execution's non-interruptible window becomes one chunk instead of the whole forward scan.
- What it changes semantically: records leave in LIST order instead of reverse list order, so the free list's order
  after a CREVOKE is reversed, and later CDERIVEs take slots in the other order (the crevcost ids p10-p12 change; the
  reference cap_rev_kill_step, capstone-qemu da49602d76, releases from the end). A check failure in a later chunk
  finds earlier chunks released, as today (per chunk, not per instruction). This needs the semantics owner's ruling
  and a twin change before it can be a seal; the sim is an experiment either way.
- Predictions (with K64, PwTlbN 16): accesses per node 2.05-2.15; contiguous L1D misses per node at 10k 0.9-1.1
  (one pass); scattered walks per node 1.9-2.1 (check read and release write, above the cliff), and 0.9-1.2 with K15.
  Sim cycles per node: contiguous 10k 45-60 % of K64's; scattered 10k 45-65 %. The scan phase: zero (no write-free
  stretch longer than one chunk's check).
- Ids p10-p12: the free list after the release is o, then the run in reverse list order popped first; the predicted
  ids are computed from the new push order before the run and written into the arm's comment.

**L4, more than one request in flight (prefetch)** (an RTL change in ex_stage's record-table channel and the unit).
- Today the channel is single-outstanding (pw_unit_rd_pend_q, "the channel is single-outstanding"), and every request
  leaves from flops with a registered response.
- The form tried: when the unit reads slot s in a forward walk over a contiguous run, the walker issues a read of slot
  s + 1's line ahead into the L1D (a cache fill, no new unit state). It helps only when the next record is the next
  slot (contiguous); scattered runs are a pointer chase and get nothing.
- Predictions: contiguous 10k L1D misses per node down by 0.5-1.0 (to 1.0-1.5 with today's two passes); sim cycles per
  node 10-30 % below the same build without it; scattered unchanged (+-2 %).
- Risk named before the work: the channel feeds the record cone that the cone-cut rule keeps flop-bounded; any
  combinational path added there goes to a synthesis-only gate before anything else.

**Combined.** The candidate is the set of levers that each pay alone, run together on c1k, s1k, c10k, s10k, c100k,
s100k, and the 10k timer arms, with predictions written as the products of the measured single-lever ratios before the
combined run.

**Chain against fan.** P1 timed a chain (each record a child of the previous, crvtime.c); crevcost times a fan. A
CC_CHAIN arm (c10k, s10k at K64): accesses, walks and L1D misses per node within 2 % of the fan's, cycles within 3 %.
Line B walks the list, and depth only changes the depth compare.

**The timer arm** (c10k-t, s10k-t) on each lever that pays: checksums pair with the twin; restarts at most p8; with L3,
the at-site traps equal the ticks the CREVOKE spans (no scan window for a tick to wait out), where K64 today takes
fewer traps than ticks on scattered runs (silicon 29 of 43, 131 of 195).

## Then

A lever that pays in sim goes into ONE experimental bitstream with the others that pay: lint numbers with the hash,
claim-auditor over the diff, a synthesis-only gate under synth-guard if it adds a wide comb function (L2's compare,
L4's channel), the full build under synth-guard, a crevcost board session (bare, short) on it, slotted by runtime.

## Addendum 1 (2026-12-01, before the L3 runs): the L3 build, the ruling, and its arms

- **The semantics owner's ruling (runtime, 2026-12-01):** build and measure L3 as an experiment with the list-order
  release. Its arms compare cost and the table's validity and checksum invariants only, never id sequences against the
  reference; the order change is a known divergence, recorded here and in any bitstream README; no seal and no twin
  change without a separate ruling after the numbers.
- **The build:** capstone-ariane branch crevoke-levers (worktree lev-wt, from 9c8cff3c2), core/capstone_sublet_life.sv
  under `ifdef SL_FWD1`: a forward check of up to KCHUNK records into a {slot, generation} buffer, their release from
  the buffer (one write each, no re-read), the splice operand -> next and next -> operand, then the end, PARTIAL, or the
  next chunk. Without the define the file preprocesses token-identical to b42c8c644's (verilator -E -P, compared
  token by token); lint (-Wall, unused off) is clean with and without the define, at K 64, 16 and 15.
- **Arms:** SL_FWD1 at K64: c1k, s1k, c10k, s10k, c10k-t, s10k-t; SL_FWD1 at K16 and K15: c10k, s10k.
- **Predictions, refining L3 above (accesses now 2 per node: the check read and the release write):**
  - accesses per node 2.0 + about 3/K (the operand write and next's read and write per chunk): K64 2.03-2.10, K16 2.15-2.25;
  - contiguous L1D misses per node at 10k: 0.85-1.15 (sim baseline 1.706);
  - scattered walks per node: K64 1.9-2.1 (the release write misses above the cliff); K16 and K15 0.9-1.2 (the
    check reads 16 or 15 pages and the release revisits exactly those, inside the 16 entries);
  - ids (a validity check of this build's own order, not a comparison with the reference): the fan's list is o, then
    the children newest first, released in list order with o last, so the free list reads o, the first child, the
    second: contiguous 0x80000007 0x80000008 0x80000009 at every N; scattered 10k (P = 40) 0x80000100 0x80000200
    0x80000300, and 1k (P = 32) the same;
  - dead-o 0x19, cause 0, one M trap; each timer arm's checksum equals its twin's (the L3 twin, not K64's);
  - timer arms: at-site traps equal to the ticks the CREVOKE spans within 1 (no non-interruptible scan);
  - the scan phase (scanphase.py): no write-free stretch longer than one chunk's check, so its "scan" reading is under
    K x 30 cycles.

## Addendum 2 (2026-12-01, before the L2 runs): the L2 build and its arms

- **The build:** capstone-ariane crevoke-levers-l2 ae87ebca1 (= 2a2e2f246 plus ex_stage.sv's SL_SIM_PWTLBN, the record
  TLB's entries, round-robin pointer sized to it). Token-identical with the define off under CAPSTONE_SUBLET_FMT and
  CAPSTONE_ITFC_EN; the define-on output differs. (A first identity check without CAPSTONE_ITFC_EN compared a file with
  the TLB block preprocessed away, and its define-on control did not fire; it was discarded.)
- **Arms and predictions (per node, n = N + 1):**
  - l2a, PWTLBN 64, K64 (today's two passes): s10k walks 2.9-3.1 (65 pages a chunk: the cliff); c10k unchanged within
    2 % of kc64 in cycles.
  - l2b, PWTLBN 64, K48: s10k walks 1.9-2.3 (the forward scan's miss stays); cycles per node 4-10 % below kc64's s10k.
  - l2c, PWTLBN 64, K48, SL_FWD1 (L3 with L2): s10k walks 0.9-1.2, accesses 2.05-2.15; c10k accesses 2.05-2.15; ids
    as Addendum 1's L3 rule.

## Addendum 3 (2026-12-01, before any Sstc run): Sstc and the time CSR, both cores

*Asked by the lead through runtime: Sstc in Full (b42c8c644) and Plain (rvbase 8db8f9cda), batched into the experimental
Full bitstream with the levers that pay, and a separate Plain build. An experiment for after the campaign; no seal
changes without the lead's word after numbers. Software (DTS isa string, OpenSBI STCE/TM, dropping the rdtime and
set_timer emulation) is runtime's.*

- **What exists:** upstream CVA6 master's csr_regfile.sv has no stimecmp, no menvcfg.STCE and no S-timer source (read
  2026-12-01). Ours: riscv_pkg.sv :124 "stce; not implemented". Neither core implements the time CSR (no CSR_TIME
  read case), so every rdtime traps to M ("fast rdtime 119 cycles per op", the Line B final-campaign plan :18), and the
  core never sees mtime, only the CLINT's compare (csr_regfile :50, :2337).
- **The build (Full):** capstone-ariane sstc-full f5015e3f0 (on 9c8cff3c2 = b42c8c644 + crevcost tests): the CLINT's
  mtime registered into the core; the time CSR read; stimecmp 0x14D (M always, S only with STCE and TM); menvcfg.STCE;
  with STCE set, STIP = registered (mtime >= stimecmp), M's writes ineffective. Plain gets the same change on
  8db8f9cda in a separate branch.
- **Directed test sstc.S**, self-checking (TESTNUM in gp; a miss writes tohost = 2*TESTNUM + 1):
  - on f5015e3f0: SUCCESS (tohost 1), all eight checks;
  - the control, the same ELF on b42c8c644's RTL (lev2-wt, no defines): FAIL at check 1 (STCE does not read back),
    tohost 3. If it passes there, the test proves nothing.
- **Gates:** the lint gate (counters at baseline except an explained UNUSEDSIGNAL move); claim-auditor over the diff;
  the 95-test sweep against the b42c8c644 sweep (values identical, no test uses stimecmp, time or menvcfg.STCE);
  a synthesis-only gate first, because the CSR read and privilege cone is on the standing UNOPTFLAT list (the new terms
  are flop-sourced: stce_q, mcounteren_q, priv_lvl_o, mtime_q).
- **Predicted gain** (before any build): per 100 Hz tick the M-timer interrupt round trip (81 + 251 = 332 M-mode
  instructions, b5b2-ticklog RESULTS :36), the kernel's sbi_set_timer ecall into M and the tick's rdtime traps (about
  119 cycles each) go away: about 1,000-2,500 cycles per tick, 4-10 % of the ~25.7k cycles per tick outside the
  program, and 0.4-1.0 % of mcf's total cycles (250k cycles per tick at 25 MHz). Programs that read the clock often
  (vDSO clock_gettime) gain more, from the time CSR alone. The tick log has M-path instructions, not cycles, and does
  not separate set_timer or count rdtime, so this stays a band.

## Addendum 4 (2026-12-01, before any Sstc run): check 9, OpenSBI's probe, and the control's new reading

- Runtime's requirement: OpenSBI sets menvcfg.STCE only after its own M-mode probes succeed (sbi_hart.c :669-672
  mcountinhibit then menvcfg readable = priv 1.12; :695-701 stimecmp; :147-157 STCE) and with 1.12 writes menvcfg's
  CBZE/CBCFE/PBMTE (:108). A trap or a non-WARL readback there would leave Sstc off and read as "no gain".
- sstc.S gains check 9, run first in M: mcountinhibit, menvcfg and stimecmp read with no trap; menvcfg written all-ones
  reads back exactly 0x8000000000000001 (STCE | FIOM). By source both trees read mcountinhibit (PerfCounterEn = 1 in
  both configs) and menvcfg. Builds: sstc-full 260fcbe2b, sstc-plain 82e942f88 (the test byte-identical).
- **Predictions:** on 260fcbe2b and 82e942f88, SUCCESS (tohost 1). The control on b42c8c644's RTL now fails FIRST at
  check 9 (its M-mode stimecmp read is an illegal instruction), tohost = 2 x 9 + 1 = 19, replacing Addendum 3's
  "check 1, tohost 3".
- **Parallel runs (the lead's request for three containers):** each lane runs in its own worktree and model build; the
  Anvil regeneration, the one step that must not overlap (CLAUDE.md), runs under a shared lock file
  (/mnt/hdd/<user>/capstone/locks/anvil.lock, run-arm-l.sh). The two lanes that start while kc-run.sh's unlocked runner
  is active wait for its last regeneration (kc32's) to finish first.

## Addendum 5 (2026-12-01, before any Sstc run): the claim-auditor's read, and checks 10-13

- **Audit of the Sstc diff** (claim-auditor, read-only, no run): the time CSR and Sstc SUPPORTED as RTL for this
  configuration (RVH = 0; the STIP override is the last mip_d assignment; delivery and wfi read mip_q; TM gating covers
  0xC01 for S and U; every new term flop-sourced, the compare registered). "No behaviour change unless software sets
  STCE" REFUTED for our firmware: OpenSBI's own M-mode probe finds stimecmp and sets STCE at hart init, and the time
  probe moves its clock to the CSR (runtime confirmed the same in the firmware the board boots: sbi_timer.c :140-146,
  :151 MIE.MTIP harmless with mtimecmp = -1). Synthesis-only gate first: stce_q and mcounteren_q[1] are new inputs to
  read/update_access_exception, beside the UNOPTFLAT-listed cone. Recorded, not fixed: a stimecmp write reaches mip_q
  about 3 cycles after commit, so an sret inside that window could take one spurious S timer interrupt.
- **Checks 10-13 added** (sstc-full 383e1c620, sstc-plain c2733742c, the test byte-identical): 10 U rdtime illegal with
  scounteren.TM = 0 and legal with both TM set; 11 U stimecmp illegal; 12 wfi wakes on the compare with SIE clear and
  sip.STIP reads 1; 13 the time CSR within [mtime - 2, mtime + 64) of the CLINT's mtime read over MMIO.
- **Predictions:** SUCCESS (tohost 1) on 383e1c620 and c2733742c. The controls (b42c8c644's RTL; 8db8f9cda's) still fail
  first at check 9, tohost 19. The sim RTC ticks mtime every 4 cycles (ariane_tb.cpp :372-374 toggles rtc_i every
  other step), so check 4's 64 ticks take about 256 cycles, far inside its spin bound. Pass evidence is the tohost
  value, not the SUCCESS line (the testharness also prints SUCCESS at the cycle limit).

## Addendum 6 (2026-12-01 ~07:00Z): readings of L1 K15/K8, L3 K64, L2 and Sstc; one withdrawn clause; the L2 control (written before the control runs)

Readings are per node (n = 10,001), from the RVFI logs by the vector extractor and the scan-phase reader (the
extractor reproduces the c1k checksum 0x2d9d2bfa18d767f6). Every run's PROVENANCE names its commit; "dirty" runs
differ from the commit only under verif/ (the chain arm's testlist, the Sstc test copied for the control).

**Withdrawn (Addendum 3):** "4-10 % of the ~25.7k cycles per tick outside the program". The 25.7k figure came from
the qualification kernel (HZ_PERIODIC, TRAP_TEST, no fast rdtime) and included page faults and syscalls (runtime,
dev 43140db4af9b). The prediction itself stands: 1,000-2,500 cycles per tick, 0.4-1.0 % of total at 250k cycles per
tick; it was bounded from the M-mode paths, not from that figure.

**L1, K15 and K8** (s2pre-wt, b42c8c644 + SL_SIM_KCHUNK):

| arm | cycles/n | walks/n | acc/n | L1D/n | scan | vs K64 cycles |
|---|---|---|---|---|---|---|
| K64 c10k | 161.3 | 0.005 | 4.079 | 1.706 | 494,980 | |
| K15 c10k | 162.9 | 0.005 | 4.334 | 1.706 | 494,686 | +1.0 % |
| K8 c10k | 165.1 | 0.005 | 4.625 | 1.706 | 494,644 | +2.4 % |
| K64 s10k | 206.8 | 3.027 | 4.079 | 2.653 | 551,060 | |
| K15 s10k | 205.5 | 2.130 | 4.334 | 2.494 | 547,916 | -0.6 % |
| K8 s10k | 200.8 | 2.060 | 4.625 | 2.283 | 547,460 | -2.9 % |

- Walks 1.9-2.3 (K15 2.130, K8 2.060): as predicted. Accesses 4.33 and 4.6 +-0.05 (4.334, 4.625): as predicted.
  Contiguous within +6 % at K8 (+2.4 %): as predicted. Scan unchanged within 1 % (-0.06 % c, -0.6 % s): as predicted.
  Ids and checksums equal K64's.
- **MISS: scattered cycles 5-10 % below K64.** Read -0.6 % (K15) and -2.9 % (K8). One walk per node fewer buys about
  2-6 sim cycles once the added accesses are paid. In sim a record-TLB walk is cheap (see L2 below: about 4 cycles
  each with the table in the L1D), so L1 is a NULL in sim. Silicon's walk cost may differ; nothing here measures it.

**L3, one pass, K64** (lev-wt crevoke-levers 2a2e2f246, SL_FWD1, clean):

| arm | cycles/n | walks/n | acc/n | L1D/n | ids p10-p12 | checksum |
|---|---|---|---|---|---|---|
| c1k | 64.2 | 0 | 2.056 | 0.001 | 0x80000007 0x80000008 0x80000009 | 0xb77fa93c5df4673f |
| s1k | 116.6 | 1.980 | 2.056 | 0.838 | 0x80000100 0x80000200 0x80000300 | 0x2dba475a39a09af7 |
| c10k | 111.8 | 0.003 | 2.048 | 0.852 | as c1k | 0xbe8bd2c373d8299b |
| s10k | 116.6 | 2.002 | 2.048 | 0.838 | as s1k | 0x68da1637f72e5348 |
| c10k-t | 112.4 | 0.006 | 2.053 | 0.853 | as c1k | = c10k |
| s10k-t | 117.3 | 2.009 | 2.053 | 0.838 | as s1k | = s10k |

- As predicted: accesses 2.03-2.10 (2.048-2.056); contiguous L1D 0.85-1.15 (0.852, at the edge); scattered walks
  1.9-2.1 (1.980, 2.002); the ids by Addendum 1's rule at 1k and 10k; cause 0, dead-o 0x19, one M trap everywhere;
  each timer arm's checksum equals its twin's; scattered cycles 45-65 % of K64's (116.6 / 206.8 = 56 %).
- **MISS: contiguous cycles 45-60 % of K64's.** Read 69 % (111.8 / 161.3).
- **MISS: scan under K x 30 = 1,920 cycles.** c10k 802, s10k 3,638 (the first chunk's 64 scattered check reads miss
  the record TLB and the prediction left that out). K64's scan was 494,980 and 551,060: the non-interruptible window
  shrinks 150-600x.
- **MISS by letter, the timer key:** "at-site traps equal to the ticks the CREVOKE spans within 1". The site took 42
  and 52 traps over 14.05 and 14.66 ticks (TICK 20,000 mtime ticks; the sim mtime advances every 4 cycles, so 80,000
  cycles a tick). Each tick takes about 3 traps at the site: the re-fetched CREVOKE traps again until the handler's
  mtimecmp store reaches MTIP, which the 11-28 crevcost PREREG itself describes (p8 at least p5). The key should
  have been on p5, the restarts. Read as a supplementary measure, not a grade: restarts per tick spanned L3
  13 / 14.05 and 14 / 14.66 (0.93, 0.95), K64 (s2pre-wt cc3, 2026-11-28) 14 / 20.3 and 18 / 26.0 (0.69, 0.69). K64's
  0.69 matches silicon's 29 of 43 (0.67).

**L2, PwTlbN 64** (lev2-wt crevoke-levers-l2 ae87ebca1, clean):

| arm | cycles/n | walks/n | acc/n | L1D/n | predicted walks/n |
|---|---|---|---|---|---|
| l2a c10k (K64) | 161.1 | 0 | 4.079 | 1.701 | (cycles within 2 % of K64: 161.1 vs 161.3, as predicted) |
| l2a s10k (K64) | 193.8 | 0 | 4.079 | 2.629 | 2.9-3.1: MISS |
| l2b s10k (K48) | 194.3 | 0 | 4.105 | 2.618 | 1.9-2.3: MISS (cycles -6.0 %, in the 4-10 % band) |
| l2c c10k (K48, SL_FWD1) | 111.5 | 0 | 2.063 | 0.846 | acc 2.05-2.15: as predicted |
| l2c s10k (K48, SL_FWD1) | 110.7 | 0 | 2.063 | 0.828 | 0.9-1.2: MISS; acc as predicted |

- l2a and l2b's ids and checksums equal K64's; l2c's equal L3 K64's, and its ids follow Addendum 1's rule.
- **Why every walk prediction missed: my model was wrong, and I have not yet shown the instrument works.** The record
  TLB's tag is slot[30:8] (ex_stage.sv :2248), so one entry covers 256 records. At 10k the whole table spans about 40
  tags in both layouts (10,001 / 256; the scattered P is 40), which is fewer than 64. The build phase before the site
  can leave all of them resident, and then the site takes no walk at any K. The "65 pages a chunk" cliff counted
  records per chunk and never capped them by the table's distinct tags. So a 10k run cannot test PwTlbN 64. At 100k
  (P = 391) it can.
- What 10k does measure, conditional on the control below: walks gone at no other change. s10k K64 drops 206.8 ->
  193.8 (-13.0 per node for 3.03 walks per node, about 4.3 cycles a walk); on L3 (l2c against l3k64) s10k drops 116.6
  -> 110.7 (2.0 walks per node).
- **The control, before it runs:** l2ctl = PwTlbN 32, K64, s10k on ae87ebca1. 40 tags cycled through a 32-entry
  round-robin TLB miss every visit. Predicted walks 2.9-3.1 per node, cycles within 2 % of K64's 206.8, ids and
  checksum equal K64's.
  - If it reads 0 walks, the counter or the define does not work with SL_SIM_PWTLBN, and every L2 reading above is
    VOID.
  - If it reads about 3, the zeros are residency, as explained.

**Sstc** (Addendum 5's keys):
- sstc-full 383e1c620, clean: `*** SUCCESS *** (tohost = 0) after 17695 cycles`. The harness prints tohost >> 1
  (ariane_tb.cpp :387-397), so tohost was 1. All 13 checks passed, far inside the 3,000,000-cycle limit. As predicted.
- The control (the same test on ae87ebca1 with no defines = b42c8c644's RTL): `*** FAILED *** (tohost = 9) after 1317
  cycles` = tohost 19, check 9 first. As predicted. The test fires.
- Lint (rtl-lint-gate.sh on 383e1c620): PASS. Every counter equals b42c8c644's reference (rtl-lint.REF.txt: LATCH 44,
  MULTIDRIVEN 3, UNOPTFLAT 39 with the 39 loop names identical, UNUSEDSIGNAL 831, ...) except UNDRIVEN 24 against 25.
  The name that left is read from a base run on the same footing, queued with the control.
- Plain (c2733742c and its control on 8db8f9cda): queued after the L3 lane.

**Standing, for the combined candidate:** L3 pays in sim (contiguous -31 %, scattered -44 % at 10k, the scan 150-600x
shorter, restarts per tick 0.93-0.95). L1 is a sim null. L2 waits on its control and on a 100k reading. L4 is not
built yet. The D-cache has one read miss slot (wt_dcache_missunit) and 16-byte lines (one record each), so a
prefetch of slot s + 1 can overlap only the unit's own work on slot s. It is built and measured next, not ruled out
on paper.

## Addendum 7 (2026-12-01 ~07:40Z): the L2 control, the chain, L4's bound, Sstc's lint by name; the L3 audit, its fix, and the fix's arms (written before those arms run)

**Readings since Addendum 6:**
- **The L2 control** (l2ctl: PwTlbN 32, K64, s10k, ae87ebca1).
  - Walks 1.951 per node, cycles 202.4 per node (-2.1 % against K64's 206.8). Accesses, ids and checksum equal K64's.
  - The VOID condition (0 walks) did not fire: the counter counts with SL_SIM_PWTLBN on, so PwTlbN 64's zeros at 10k
    are residency, and the L2 readings stand.
  - The predicted band (2.9-3.1 walks) MISSED, and the cycle band (within 2 %) missed by 0.1 point.
  - A reading after the fact, not a prediction: the forward scan cycles 40 tags through 32 round-robin entries and
    misses every record; the backward check then visits the just-filled entries in reverse and hits about half.
- **Chain against fan** (kcch, b42c8c644 + the chain edit, K64):

| arm | cycles/n | walks/n | acc/n | L1D/n | scan |
|---|---|---|---|---|---|
| c10k-ch | 168.5 (+4.5 %) | 0.007 | 4.079 | 1.846 (+8.2 %) | 564,676 (+14 %) |
| s10k-ch | 215.4 (+4.2 %) | 3.030 | 4.079 | 2.819 (+6.3 %) | 634,097 (+15 %) |

  - As predicted: accesses equal and scattered walks within 2 %.
  - MISS: L1D (within 2 %) and cycles (within 3 %). On Line B in sim a chain costs about 4 % more than a fan, most of
    it in the scan. No mechanism for the L1D rise is claimed.
  - The chain's ids (0x80000007/8/9, 0x80000100/200/300) and checksums equal L3's fan readings. A chain's list runs
    in the reverse order of a fan's, so releasing from the end leaves the order L3 gives a fan.
- **L4, bounded and not built.**
  - In l3k64 c10k, consecutive forward-check reads come every 57 cycles on a miss (7,722 pairs) and every 6 on a hit
    (1,569): PW-LOOK lines inside the CREVOKE window.
  - The D-cache keeps one read miss in flight (wt_dcache_missunit mshr_q) and the record channel is
    single-outstanding (ex_stage :2238). So a prefetch of the next line can start only after the current read
    returns, and overlaps only the unit's own work before its next request.
  - Bound: at most the 6-cycle hit period per miss, times 0.852 misses per node, so at most 5.1 cycles per node
    (4.6 % of 111.8) contiguous, and 0 scattered.
  - The base PREREG's L4 band (10-30 %, misses down 0.5-1.0 per node) assumed misses could overlap. It is withdrawn
    here, before any L4 build. A real gain needs a second outstanding read in the D-cache and the channel: a cache
    change, not a lever.
- **Sstc lint by name.**
  - A base run on the same footing (lev2-wt, no defines = b42c8c644's tokens) reads UNDRIVEN 24 and UNUSEDSIGNAL 831.
  - The Sstc tree equals it by name in UNDRIVEN, UNUSEDSIGNAL (810 distinct names, identical sets), LATCH, MULTIDRIVEN
    and UNOPTFLAT.
  - Addendum 6's "UNDRIVEN 24 against 25" is the reference file standing one above b42c8c644's actual count. Sstc
    adds no lint name.
- **Sstc wiring outside the lint's top** (cva6): mtime is declared before use in ariane_xilinx.sv (Full :268, :791,
  :849; Plain :255, :771, :812) and in both testharnesses; the CLINT drives mtime_o = mtime_q on the core clock.

**The L3 audit (claim-auditor over 2a2e2f246, read-only, 2026-12-01):**
- **Supported.**
  - Define-off is token-identical to b42c8c644 (4,273 tokens, with a one-token mutation control).
  - There is no stop between the release writes and the splice.
  - Empty runs, runs of exactly K members, and generation handling are correct on well-formed tables.
  - No latch, multi-driver or new comb path. Requests still leave from flops, and nothing touches a loop-list cone.
  - Status codes are unchanged. The saved-position logic is dead under the define, and nothing else reads it.
- **Failure A: confirmed here at source** (capstone_sublet_life.sv S_KF_R :771, S_KFS_NW :816, S_KF_DEC :828).
  - The record after a full chunk was taken as the splice target unread.
  - The operand was linked to it, it was written with prev = the operand, and the next chunk's prev check on it
    compared against that write.
  - One corrupt next pointer in a chunk's last member then went undetected. Into a member of the same chunk: status
    0, a freed record linked live. Into a live record of another list: status 0, a prev left dangling there. To the
    operand: a self-loop written. Out of range: 29 after the chunk's release.
  - The old path and the reference return 29 with no write in all four.
  - All 156 boundaries of a 10k arm pass on a well-formed table, which is why no reading so far could show it.
- **Failure B, for the semantics owner** (runtime; not mine to rule).
  - L3 releases a chunk's prefix, so at a PARTIAL stop a live record can sit under a released ancestor: o -> B at
    depth d + 2 after A (d + 1) was released.
  - That is a state no sequence of complete operations produces. The reference releases a suffix so that it never
    does (capstone-qemu da49602d76, above retire()).
  - Consequences between a stop and its restart:
    - CDERIVE(o) then CREVOKE of the new child revokes B, which is not that child's descendant;
    - a CDERIVE from the run's first member answers 25 where the reference succeeds.
  - Addendum 1's ruling covered the free-list order and ids, not this.
- **Corrections to this file.**
  - The L3 section's line "A check failure in a later chunk finds earlier chunks released, as today" is wrong for L3. The
    old path's forward scan finds a not-live record, a cycle, `cur == id` and the visit bound before its first
    write, and only back-link failures per chunk. L3 finds all of them per chunk.
  - The header's "every check of an operation precedes its first write" (:34) no longer holds for CREVOKE under the
    define.
  - Under L3 a stop record whose prev does not name the last member answers 29, where the reference repairs it.
- **Synthesis risk named by the audit, for the gate:** the chunk buffer fb_slot_q/fb_gen_q is 64 x 63 bits, unreset in
  an async-reset process, written by variable index and read through a 64:1 mux on rix_q. That goes to the
  synthesis-only gate with this module's per-hierarchy utilization before any full build.

**The fix and its arms (capstone-ariane crevoke-levers-fix):**
- 5788730f5 (tests only, on 2a2e2f246): b5b2-crevcost -DCC_CORRUPT=k, contiguous, CC_N 200. The list is o (7), then
  207 ... 8. M overwrites one next pointer just before the site:
  - x1: the 64th member (slot 144) -> 150, a member of the same chunk;
  - x2: 144 -> o (7);
  - x3: 144 -> 5000, never allocated;
  - x4 (the control): the 11th member (197) -> 200, inside the chunk.
  The default images are byte-identical to the test's previous text.
- 54eb2c202: the chunk-full test moves into S_KF_W after the member checks, so the boundary record is checked like a
  member (reachable, live, prev = the last member, not the operand), and ends the run if it is not deeper. One more
  read per full chunk.
- **Predictions (positions as the 11-28 crevcost PREREG):**
  - **xbase** (5788730f5, no define = the old path), x1-x4: p1 0x1d, p10-p12 0x800000d0 0x800000d1 0x800000d2 (the
    never-used slots after 207; the CREVOKE wrote nothing), p13 0x0 (o is still live), p15 0x1.
  - **xunfix** (5788730f5 + SL_FWD1): x4 equals xbase at p1 and p10-p15. x1 p1 = 0x0. x2 and x3 p1 = 0x1d with p14
    different from xbase's (a chunk was released first).
  - **xfix** (54eb2c202 + SL_FWD1): x1-x4 each equal xbase at p1 and p10-p15, checksum included.
  - **l3fix** (54eb2c202 + SL_FWD1, K64; c1k s1k c10k s10k c10k-t s10k-t):
    - ids and checksums equal l3k64's;
    - record accesses +1 per full chunk: 10k 20,481 + 156 = 20,637 (+-2), 1k 2,058 + 15 = 2,073 (+-2);
    - cycles within 1 % of l3k64's;
    - each timer arm's checksum equals its twin's.
  - Lint on 54eb2c202 with and without SL_FWD1: no new name outside capstone_sublet_life.

## Addendum 8 (2026-12-01 ~08:30Z): the semantics owner's condition on failure B, L3 at K16/K15, Plain Sstc; the window arms' predictions (written before they run)

**The ruling (runtime, 2026-12-01):** failure B, prefix-first release, is ACCEPTED for the experiment bitstream and
stated in its README as a divergence from the reference's reachable-state invariant. It is NOT accepted for a campaign
seal without a further ruling.
- The condition: sim arms that run lifetime operations in the window between a stop and its restart. After the restart:
  - no record derived from o, before or during the window, is live;
  - every record outside o's subtree is unchanged.
  If any arm leaves a live descendant or changes an outside record, L3 is out.
- The README also logs that L3 detects a not-live record, a cycle or the visit bound per chunk, after earlier chunks
  are released.
- SL_FWD1 is enabled on crevoke-sstc-exp once these arms read as predicted.
- Runtime's argument: every record left live at a stop is inside o's run, so the restart revokes it, and anything
  derived in the window lands deeper than o inside the run. I checked the one route to under-revocation, a window
  CREVOKE running past o's run. A new child X of o sits at depth d + 1, so X's run ends at the first record no deeper
  than d + 1, which is inside o's run.

**L3 at K16 and K15** (lev-wt 2a2e2f246, SL_FWD1):

| arm | cycles/n | walks/n | acc/n | L1D/n | scan |
|---|---|---|---|---|---|
| K16 c10k | 112.9 | 0.003 | 2.188 | 0.852 | 514 |
| K16 s10k | 116.0 | 1.011 | 2.188 | 0.837 | 863 |
| K15 c10k | 113.0 | 0.003 | 2.201 | 0.852 | 508 |
| K15 s10k | 116.3 | 1.015 | 2.201 | 0.837 | 800 |

- As predicted: scattered walks 0.9-1.2 and accesses 2.15-2.25 (K15 inside K16's band). Ids and checksums equal K64's.
- MISS: the scan under K x 30 (480 and 450). Read 508-863.
- Cycles: within 1 % of L3 K64 (111.8, 116.6). The halved walks buy nothing in sim, where a walk costs about 4 cycles.
- **K16 is the experimental bitstream's chunk.**
  - Its sim cost equals K64's.
  - It halves the scattered walks, which counts if a silicon walk costs about 12 cycles. That figure is read from
    today's silicon gap, 107.5 scattered against 70.4 contiguous per node at 3 walks per node; it is not measured.
  - It shrinks the non-interruptible chunk and the chunk buffer the audit named for synthesis four times (64 x 63 bits
    -> 16 x 63).
  - K15 is not taken: it is no cheaper and not a power of two.

**Plain Sstc**, both as predicted.
- sstc-plain c2733742c: SUCCESS (tohost 1) after 13,811 cycles.
- The control on 8db8f9cda: tohost 19, check 9 first, after 455 cycles.
- The two ELFs differ only in their symbol tables (the source path); the loaded images are identical (sha256/16
  a31708c2373cb6d2). The runner's rc 2 is its disassembly step after the run, which had no ISA string.
- Plain lint: the gate's verilator flags with TARGET_CFG baseline_cv64a6_imafdc_sv39, 8db8f9cda against c2733742c.
  - Errors 0, 4,048 lines each.
  - LATCH 41, MULTIDRIVEN 0, UNOPTFLAT 33, BLKSEQ 1, UNDRIVEN 26, UNUSEDSIGNAL 269, SELRANGE 76.
  - Names identical in every class.
  - It read the edited files: its csr_regfile lines shift 2396 -> 2421, cva6 1306 -> 1309.

**The window arms** (capstone-ariane crevoke-win e2919fccd, on 54eb2c202; test b5b2-crevwin.S):
- The table is crevcost's.
- S builds Z (the root's child), Z2 (Z's child), o (the root's child), A (o's child) and 200 children of A. The list is
  root, o, A, a_200 ... a_1, Z, Z2, 6, 5, 4; depths o 1, A 2, a_i 3, Z 1, Z2 2. B = a_185, the first record after an
  L3 first chunk of 16.
- M arms the timer 16 mtime ticks before CREVOKE(o). The first timer trap at the site after a PARTIAL (the R-43 replay
  counter moved) turns the timer off and sends S to the window. The window runs the arm's operations and jumps back:
  - w0: nothing (the control);
  - w1: X = cderive(o), then crevoke(X);
  - w2: Y = cderive(B);
  - w4: W = cderive(A);
  - w7: all three.
- After the restart M walks the root's list and compares Z (next, depth, generation) and Z2 (both words) with its
  snapshot from before the site. S then derives from o, A, a_200, B, X, Y, W, Z and Z2.
- Builds: wbase = 54eb2c202 + the test, no SL_FWD1 (the old path, b42c8c644's tokens), SL_SIM_KCHUNK 16. wl3 = the
  same + SL_FWD1.
- Predictions, positions 1-21 (cause; replays; windows; (i) derive and revoke; (ii); (iii); list count; list hash;
  Z flag; Z2 flag; o, A, a_200, B, X, Y, W, Z, Z2; M traps):
  - every arm, both builds:
    - p1 0x0, p2 at least 1, p3 1 (p3 0 makes the arm VOID: no window ran);
    - p8 6 (root, Z, Z2, 6, 5, 4), p9 one value for all ten runs, p10 1, p11 1;
    - p12-p15 (o, A, a_200, B) 0x19, p19 and p20 (Z, Z2) 0x0;
  - w1 and w7: p4 0x0, p5 0x0, p16 (X) 0x19;
  - w2 and w7: p6 0x0, p17 (Y) 0x19;
  - w4 and w7: p7 0x0 on wbase (A still live) and 0x19 on wl3 (A released). p18 (W) 0x19 on wbase. On wl3 W is never
    made, so p18 reads what an unmade register reads in w0;
  - positions of capabilities an arm does not make (p16-p18) read the same value in both builds;
  - p21: wbase and wl3 equal in w0, w1 and w2. In w4 and w7, wl3 = wbase + 1 if a derive from an untagged register
    traps (p16 in w0 nonzero), and equal otherwise.
- **The property the ruling names** is the conjunction of: p12-p18 dead wherever the capability was made; p8 and p9
  equal to wbase's; p10 = p11 = 1. A miss on any of these in a wl3 arm with p3 = 1 takes L3 out.

## Addendum 9 (2026-12-01 ~09:00Z): the corrupt-pointer arms and the L3 regression graded, Sstc's Line B regression, the window arms' first run VOID and the test fixed; the re-run's predictions before it runs

**Corrupt-pointer arms** (lev5-wt; Addendum 7's predictions):
- xbase (5788730f5, the old path), x1-x4: p1 0x1d, p13 0x0, p15 0x1, as predicted.
  - **MISS (my derivation):** p10-p12 read 0xd0 0xd1 0xd2, not 0x800000d0... The slots are the predicted ones (the
    never-used slots after 207). Those slots were never released, so their generation is 0 and bit 31 is clear. An id
    reads 0x8000xxxx only once its slot has been released.
- xunfix (5788730f5 + SL_FWD1), as predicted:
  - x1 p1 0x0: failure A, the corrupted boundary record spliced unread and the CREVOKE succeeding.
  - x2 p1 0x1d, checksum 0xd40bc9e83112ac97 (xbase 0x915a34c62b5fffbc), M traps 7.
  - x3 p1 0x1d, checksum 0x3525c9b859d2ac97 (xbase 0x915a34c62b5fd8a2), M traps 2.
  - x4 equals xbase at p1 and p10-p15.
- xfix (54eb2c202 + SL_FWD1): x1-x4 equal xbase at p1 and p10-p15, checksums included, as predicted. Failure A is fixed.
- l3fix (54eb2c202 + SL_FWD1, K64) against l3k64, as predicted:
  - ids and checksums equal on all six arms, and each timer arm's checksum equals its twin's;
  - record accesses +15 at 1k (2,073) and +156 at 10k (20,637), one per full chunk;
  - cycles -0.02 % to +0.21 %.
- Lint on 54eb2c202, without and with SL_FWD1: errors 0, LATCH 44, UNOPTFLAT 39, UNDRIVEN 24. Names are identical
  without and with the define and against the b42c8c644 base, so no name is new, as predicted.

**Sstc's Line B regression (Full):** the 2026-11-26 crvcreg list, 40 B5b-2 tests + 17 Sublet tests.
- Base lev2-wt ae87ebca1 with no defines (b42c8c644's tokens) against sstc-wt 383e1c620.
- 57/57 identical in exceptions, readings and retired counts.
- 57/57 identical in their RVFI traces (sweep-tools 48969d26a), 0 parked.
- The trace comparator fires on a one-character change to one line of one trace (b5b2-mwrite).

**The window arms' first run is VOID** (crevoke-win e2919fccd; wbase and wl3, all five arms):
- Every arm ran to the 3,000,013-cycle limit with no print.
- In each, 24,873 timer traps were taken at the site, and m_irq found mhpmcounter5 equal to its snapshot every time.
  The test re-armed the timer a fixed 16 ticks ahead, and MTIP was pending again at every mret, so each trap was taken
  before the CREVOKE issued.
- No window ran. Those runs say nothing about the property.
- **The fix**, b67748915 (crevoke-win, test only):
  - A trap that finds no PARTIAL re-arms CW_TICK ticks later than the previous one.
  - capstone_sublet_life.sv's header :40-51 states that the unit stops only at a chunk boundary. So the first delay that
    lets the CREVOKE issue gives a PARTIAL that has released at least one chunk, and with a linear step the stop is the
    first boundary after MTIP rises.
  - Prints, positions and the window's code are unchanged.

**Re-run predictions:** Addendum 8's, unchanged, for b67748915, wbase and wl3 as defined there. One dependence was not
written in Addendum 8:
- wl3's p6 = 0x0 in w2 and w7 (B live in the window) holds only if the stop is the FIRST chunk boundary. A later stop
  has released B, and p6 then reads 0x19.
- A p6 of 0x19 on wl3 is therefore a stop-position reading, not a property miss. B's liveness in the window is not
  part of the property. If it happens, the arm is re-run with the stop pinned before p6 is graded.
- The p6 key is graded together with the stop's position: which records are released when the window opens, read
  from the trace's record writes.

## Addendum 9, part 2 (2026-12-01 ~09:40Z): b67748915's window arms read; the test fixed again; the re-run's predictions before it runs

**b67748915** (lev6-wt .sup/wbase and wl3):
- Every arm completed, SUCCESS.
- **MISS:** p3 (windows) read 7, 9, 9, 9, 10 on wbase and 7, 1, 8, 8, 1 on wl3, against 1. The test opened more than
  one window:
  - The window path turned the timer off, but MTIP was still pending, so the next trap landed in the window itself.
  - That trap was not at the site, so the re-arm path turned the timer on again, and every later PARTIAL opened
    another window.
  - The window also opened on the replay counter alone.
- The readings are kept and not graded. Every wl3 arm read the property anyway:
  - p12-p15 0x19; X 0x19 where made; Y 0x19 in w2, where it was made;
  - p8 6 and p9 0x186b000006ba48, both equal to wbase in all five arms;
  - p10 = p11 = 1.
- One reading the design did not foresee. In w7 on wl3, with one window, (i) succeeded (p4 = p5 = 0) and then (ii)'s
  derive from B failed (p6 0x19). In w2 on wl3, Y was made (p17 0x19 means a tagged Y whose record is dead).
  - The hypothesis, from the release rule:
    - L3's first chunk (A, a_200 ... a_186) is released and spliced out, so after the stop the list reads o, B,
      a_184 ... a_1, Z.
    - (i)'s X = cderive(o) is inserted after o at depth 2, so B ... a_1 (depth 3) follow it deeper.
    - crevoke(X) then revokes B and A's remaining children, which are not X's descendants.
  - On the old path, A is still in place after the stop, so X's run is empty.
  - This is a window-visible divergence. It is not a miss of the ruling's property: every record it kills is derived
    from o, and no record outside o's subtree changes.

**The fix**, 891afd594 (crevoke-win, test only; prints and positions unchanged):
- Once a window has run, a timer trap turns the timer off and returns.
- A window opens only when the counter moved AND word 1 of A or of a_1 differs from M's snapshot at the arm.
- M stores word 1 of A, B and a_1 at the window's entry, and B's again after (i), to wsnap (0x80004178 + 16/24/32/40).
  Reader: wsnap.py, which reports a missing entry store as an error; it fired on a b67748915 log.

**Predictions for 891afd594**, wbase and wl3 as in Addendum 8. Where nothing is said, Addendum 8's prediction stands.
- Every arm, both builds: p3 = 1 exactly. Exactly one window-entry store; p1 0x0; p2 at least 1.
- p8 6 and p9 0x186b000006ba48 (b67748915's value) in all ten runs; p10 = p11 = 1; p12-p15 0x19; p19 = p20 = 0x0.
- Stop position, from wsnap:
  - wbase: a_1 moved, A unchanged, at the window's entry (the old path releases from the run's end).
  - wl3: A moved, a_1 unchanged (prefix-first).
  - wl3 in w2: B live at the entry, p6 0x0 (the stop at the first chunk boundary; Addendum 9 part 1's dependence).
- (i), w1 and w7: p4 = p5 = 0x0 and p16 0x19 on both builds.
  - B after (i): unchanged on wbase; MOVED on wl3. This is the over-revocation hypothesis above, graded here.
- w7: p6 0x0 on wbase; 0x19 on wl3, because (i) has killed B. p17 0x19 on wbase; 0x18 on wl3 (Y never made).
- w2: p6 0x0 and p17 0x19 on both builds.
- w4 and w7: p7 0x0 on wbase and 0x19 on wl3. p18 0x19 on wbase, 0x18 on wl3.
- p21 counts the failing derives. w0-w2 0x7 on both builds; w4 0x7 / 0x8; w7 0x7 / 0x9 (wbase / wl3).
- **The property (the ruling's key)**, unchanged: in every wl3 arm with p3 = 1, every capability made is dead after the
  restart, p8 and p9 equal wbase's, and p10 = p11 = 1. A miss takes L3 out.
- The over-revocation in the window is reported to the semantics owner either way. It is a further divergence for the
  experiment's README if confirmed.

## Addendum 9, part 3 (2026-12-01 ~10:00Z): the window arms graded; the semantics owner's ruling on the over-revocation; L3 enabled; predictions for the enabled hash's gates before they run

**891afd594's window arms** (lev6-wt .sup/wbase and wl3; winvec.py and wsnap.py):
- Every position of Addendum 9 part 2 read as predicted, in all ten runs.
- Each run had exactly one window-entry store, p1 0x0, p2 1, p3 1. p8 6, p9 0x186b000006ba48, p10 = p11 = 1 everywhere.
- The stop:
  - wbase: a_1's generation 0 -> 1, A unchanged.
  - wl3: A's generation 0 -> 1, a_1 unchanged.
  - B live (generation 0) at the entry in every run.
- (i), w1 and w7: p4 = p5 = 0x0 and X dead after the restart, on both builds. B's generation after (i) was unchanged on
  wbase and **0 -> 1 on wl3**: the over-revocation, as predicted.
- p6, w7: 0x0 / 0x19 (wbase / wl3). p6, w2: 0x0 on both. p7, w4 and w7: 0x0 / 0x19.
- p17 and p18 are 0x19 where the capability was made, and 0x18 where it was not (Y in w7 on wl3; W in w4 and w7 on wl3).
- p21: 7 7 7 7 7 on wbase; 7 7 7 8 9 on wl3.
- **The property holds in every wl3 arm.**
- Instrument note: in wbase w0 the harness's SUCCESS line was printed into the middle of the last CAPPRINT's commit
  line. winvec.py now also accepts a commit line cut short after "op=CAP". The RVFI log shows the print retired.
- Earlier cuts: e2919fccd's runs are VOID (a livelock, no window). b67748915's are over-windowed (7-10 windows) and
  are not graded.

**The ruling** (runtime, 2026-12-01): the over-revocation is acceptable for the experiment bitstream and inside the
property. It stays an experiment-only ruling; a campaign seal with L3 needs a separate ruling after the numbers. The
README carries the semantics owner's sentence: "in the window between a PARTIAL stop and its restart, a CREVOKE of a
fresh child of o can end records of o's run that are not that child's descendants (they are ended by o's restart in
any case)".

**L3 enabled:** crevoke-sstc-exp 2571e9cf5 (pushed), on c368554fd (the merge of 891afd594).
- capstone_sublet_life.sv defines SL_FWD1 and SL_SIM_KCHUNK 16 itself unless SL_EXP_L3_OFF is set or a build sets them,
  and undefines both at the end of the file. No other file reads either.
- The header block names the three divergences.

**Predictions for 2571e9cf5, no defines** (comb-wt; Sstc included):
- **Lint**: no name that is not in the b42c8c644 base's lint (lev2-wt lint-base). Counts equal lane I's lint-fix-on
  (LATCH 44, UNOPTFLAT 39, UNDRIVEN 24), except where Sstc's own lint (Addendum 6) already moved a count.
- **Window arms** w0/w1/w2/w4/w7: all 21 positions and the wsnap words equal 891afd594's wl3.
- **crevcost** c1k, s1k, c10k, s10k, c10k-t, s10k-t:
  - ids and checksums equal l3fix's;
  - each timer arm's checksum equals its twin's;
  - record accesses at 10k: l3k16's 21,885 + 625 (one per full chunk) = 22,510 (+-2);
  - cycles at 10k within 1 % of l3k16 (112.9 and 116.0 per node).
- **Corrupt-pointer arms**, x1-x4, at K16 (Addendum 7 ran them at K64):
  - p1 0x1d, p13 0x0 (o still live), p15 0x1 in all four.
  - x1-x3 corrupt member 64 (slot 144), the last of the 4th chunk of 16. That chunk's boundary check fails after
    chunks 1-3 (48 records) are released, so the checksum DIFFERS from xbase's. This is the per-chunk detection
    divergence, now on the bitstream's K.
  - x4 corrupts member 11, inside chunk 1, so x4 equals xbase at p1 and p10-p15.
- **sstc**: SUCCESS (tohost 1).
- **The 57-test Line B regression** against lane H's Sstc run (regsstc/regsstc1):
  - The 34 tests whose source has no CREVOKE are identical in exceptions, readings, retired counts and RVFI traces.
  - The other 23 (b5b2-crevint x3, crevsv x2, ctxport x5, nsedge, sbdrain x2; csmint, sublet-life, sublet-ns x8) have
    no identity prediction. Each difference is read, and one not caused by release order or chunk size is a miss.

## Addendum 9, part 4 (2026-12-01 ~10:15Z): the K64 baseline at 100k read; the candidate and L2's real test at 100k, predictions before they run

**Baseline base100** (lev4-wt, 2a2e2f246 with no defines = b42c8c644's tokens, plus the 100k testlist entries):
- s100k: 228.6 cycles/n, walks 3.031/n, accesses 4.078/n, L1D 2.995/n, ids 0x80000100 0x800128ff 0x800127ff, checksum
  0xfc5c662df0cc30ef.
- c100k: 175.5 cycles/n, walks 0.008/n, accesses 4.078/n, L1D 1.978/n, ids 0x80000007 0x800186a7 0x800186a6, checksum
  0x55f621f537fddaed.
- The ids are exactly the crevcost-bare PREREG's formula for 100k.
- Per node, cost grows from 10k: contiguous 161.3 -> 175.5, scattered 206.8 -> 228.6.
- Instrument note: the harness's SUCCESS line cut into the last CAPPRINT's commit line, this time at its head. simvec
  and winvec now accept a commit line cut at either end.

**The 100k arms**, branch crevoke-cand100 = 54eb2c202 (L3 with failure A's fix) merged with ae87ebca1 (the
SL_SIM_PWTLBN knob in ex_stage), plus the 100k testlist entries as verif-only dirt. Sstc is not in this tree. Its
regression is identical, and it does not touch the CREVOKE path.
- cand-c and cand-s: +SL_FWD1 +SL_SIM_KCHUNK=16, c100k and s100k.
- cand-s64: the same + SL_SIM_PWTLBN=64, s100k. This is L2's real test: 391 tags against 64 entries.

**Predictions:**
- p1 0x0, p13 0x19, p15 0x1.
- ids: c 0x80000007 0x80000008 0x80000009, s 0x80000100 0x80000200 0x80000300 (list-order release, as at 10k:
  f(1) = 0x200, f(2) = 0x300 for any P).
- Record accesses: 2.251 n (+-0.5 %), that is 225,100 +- 1,100. This is 10k's predicted K16 rate with fix A
  (22,510 / 10,001), which lane K measures. If lane K reads otherwise, this key scales with it.
- Walks: c at most 0.01 n; s (16 entries) in [0.95 n, 1.10 n].
- Cycles: c in [109, 137] per node, s in [110, 146] per node. That is L3's 10k ratio to the base (0.70 contiguous, 0.56
  scattered) +-0.08, applied to base100.
- cand-s64 against cand-s (L2 on top of L3): walks within +-5 %, cycles within +-2 %, checksum equal. L2 is predicted
  to be a null under L3 at 100k:
  - consecutive scattered members sit on different tags, and 391 tags cycle through any table up to 64;
  - each member's tag is compulsory once per pass;
  - the release pass revisits only the chunk's 16 tags, which are resident in 16 entries already.

## Addendum 9, part 5 (2026-12-01 ~10:45Z): the enabled hash's gates graded; fix A costs K16 its walk halving; K15 re-tested; the 100k walk keys re-stated before lane L reads

**2571e9cf5's gates** (comb-wt, no defines), against part 3's predictions:
- **Lint**: every count equals the b42c8c644 base and lint-fix-on (LATCH 44, MULTIDRIVEN 3, UNOPTFLAT 39, BLKSEQ 2,
  UNDRIVEN 24, UNUSEDSIGNAL 831, SELRANGE 100, errors 0). Names are identical to the base in every class. As predicted.
- **Window arms**: all 105 positions and every wsnap word equal 891afd594's wl3. As predicted.
- **Corrupt-pointer arms at K16**, as predicted:
  - x1-x3: p1 0x1d, p13 0x0, p15 1. Checksums 0x1b3de118e7b27fac, ...27e8e and ...25990 differ from xbase's.
    Detection came at member 64, the last of the 4th chunk, after 48 records were released.
  - x4: equals xbase at p1 and p10-p15 (checksum 0x915a34c62d5ffeac).
- **sstc**: SUCCESS after 17,695 cycles, the same count as on 383e1c620.
- **Regression, 57 tests** against lane H's Sstc run:
  - 52 identical in exceptions, readings, retired counts and RVFI traces, which covers all 34 tests without CREVOKE, as
    predicted.
  - 5 differ: b5b2-crevint, -mt, -sh and b5b2-crevsv-kill, -none. Exceptions and retired counts are equal. Each one's
    differing readings are exactly three kinds:
    - one cycle count, 7-14 % lower;
    - the ids derived after the CREVOKE: 0x800000cf/ce (release from the end) against 0x80000008/09 (list order);
    - the table checksum.
  - All are explained by release order and timing. crevsv's saved-position oracle cannot fire under L3 (the auditor:
    sv_v_q is never set for KILL), so those two are not passes of it.
- **crevcost**:
  - ids and checksums equal l3fix's in all six arms, and the timer twins' checksums are equal.
  - Accesses at 10k: 22,509, against 22,510 +- 2 predicted.
  - Cycles at 10k: 112.8 and 116.6 per node, against l3k16's 112.9 and 116.0 (within 1 %). As predicted.
  - One reading not registered: **scattered walks 1.872/n at 10k and 1.548/n at 1k**, against l3k16's 1.011/n.
    - Mechanism: fix A reads the record after a full chunk, so a chunk touches K + 1 = 17 tags on scattered layouts. 17
      tags cycling through the 16-entry round-robin record TLB thrash: the release pass re-misses the tags the boundary
      read evicted.
    - Addendum 8 chose K16 in part because it halved scattered walks. With fix A that is mostly gone (K64 with fix A:
      2.018/n).
    - Sim cycles barely move (a walk costs about 4 cycles in sim). The silicon cost depends on the unmeasured walk
      cost (about 12 cycles inferred).
- Instrument: the harness's output spliced a print's commit line in the middle (c1k). The readers now take a print's
  pc from its commit or writeback line, whichever survived. They reproduce every earlier vector byte for byte (l3fix,
  base100, the window runs).

**Lane L's walk keys re-stated** (written after this reading and before lane L's results):
- Part 4's "s walks in [0.95 n, 1.10 n]" and "L2 null (walks within +-5 %)" assumed 16 tags per chunk. With fix A, s100k
  at K16 is expected near 1.9 n.
- 64 entries hold 17 tags, so cand-s64 is expected near 1.0 n: L2 pays in walks on top of L3 at K16.
- Part 4's keys stay as written and are graded as written. This states the expected miss.

**K15 with fix A** (lev6-wt, crevoke-win 891afd594 = 54eb2c202 + tests, +SL_FWD1 +SL_SIM_KCHUNK=15; c10k, s10k):
- 16 tags per chunk fit 16 entries.
- Prediction:
  - s walks in [0.95 n, 1.15 n]; c walks at most 0.01 n;
  - accesses 2 + 4/K per node: K64 2.063 and K16 2.251 measured, so K15 = 22,669 +- 3 at n = 10,001;
  - ids equal K16's; checksums equal K16's;
  - cycles within 1 % of K16 with fix A (112.8 c, 116.6 s).
- If it reads so, K15 (a 15-entry chunk buffer) replaces K16 for the bitstream. The decision is recorded with the
  reading.

## Addendum 9, part 6 (2026-12-01 ~11:05Z): K15 read; the experimental chunk is 15 (eb0eed044); its gates' predictions before they run

**K15 with fix A** (lev6-wt .sup/k15fix), against part 5's predictions:
- s10k walks 1.074/n (in [0.95, 1.15]); c10k walks 0.003/n.
- ids and checksums equal K16's; cycles 112.9 and 116.7 per node (within 1 %). As predicted.
- **MISS:** accesses 22,677 against 22,669 +- 3. The rule 2 + 4/K was an approximation; this key gets no explanation.
- **Decision:** the experimental chunk is 15 (crevoke-sstc-exp eb0eed044, pushed). It has the same sim cost as K16 and
  0.8 fewer walks per record on scattered tables, and the chunk buffer drops to 15 x 63 bits.
- The same commit carries the claim-auditor's documentation findings:
  - the stop-record divergence (S_KF_W returns 29 where the reference repairs the stop's prev; corrupt tables only);
  - "every check precedes its first write" now holds per chunk only.

**The claim-auditor on b42c8c644..2571e9cf5:**
- Synthesis: PLAUSIBLE BUT UNPROVEN, which only the gate can settle.
  - New terms enter the loop-list cones update_access_exception and csr_rdata from flops only (priv_lvl_o, stce_q,
    mtime_q, stimecmp_q).
  - mtime is registered end to end (clint :59, csr_regfile :3558).
  - STIP is a flop-to-flop 64-bit compare (:3561) into mip_d (:2362).
  - The chunk buffer is fully registered, read through one 16:1 mux.
  - The auditor's estimate is +1.1k FF and +0.3-0.8k LUT in sublet_life, and +130 FF and +100-200 LUT in csr_regfile.
- Leakage: SUPPORTED. A verilator -E probe with positive controls found nothing else reading the defines.
- The L3 restart: SUPPORTED at source.
- Widths and drivers: clean on the bitstream path. time_i is unconnected in four tops that are not in the Xilinx flow.
- Process: the lint top is cva6. ariane_xilinx.sv's mtime wiring is read by hand and is correct, but nothing elaborates
  it before Vivado, so the gate runs synth_design on the ariane_xilinx top.
- STIP lags a stimecmp write by about 2 cycles. A write-and-return can take one spurious S-timer interrupt, which the
  privileged spec permits. This goes in the README.

**Predictions for eb0eed044, no defines** (lane K's set again):
- Lint: counts and names equal the base.
- Window arms: all 21 positions and the wsnap words equal 891afd594's wl3. The first chunk is now A, a_200 ... a_187.
  B (a_185) is still live at a first-boundary stop, and (i) still takes it.
- x arms, as at K16 with a different count released:
  - x1-x3: p1 0x1d, p13 0x0, p15 1. Member 64 is in the 5th chunk (61-75), so 60 records are released first. Their
    checksums differ from xbase's and from 2571e9cf5's.
  - x4: equals xbase.
- sstc: SUCCESS after 17,695 cycles.
- Regression against lane H's Sstc run:
  - the same 52 identical, in readings and RVFI traces;
  - the same 5 differ, in cycle counts, ids and checksums only;
  - their ids and checksums equal 2571e9cf5's.
- crevcost:
  - ids and checksums equal 2571e9cf5's; the timer twins' checksums are equal;
  - accesses at 10k = 22,677 (k15fix);
  - s10k walks within 2 % of 1.074/n;
  - cycles within 1 % of k15fix at 10k.

## Addendum 9, part 7 (2026-12-01 ~12:20Z): eb0eed044's gates graded; the synthesis keys for Full and Plain before either gate runs

**eb0eed044's gates** (comb-wt, no defines, rtl dirty=no), against part 6's predictions:
- **Lint**: errors 0, LATCH 44, MULTIDRIVEN 3, UNOPTFLAT 39, BLKSEQ 2, UNDRIVEN 24, UNUSEDSIGNAL 831, SELRANGE 100.
  Every count and every name equals b42c8c644's and 2571e9cf5's. As predicted.
- **Window arms**, w0, w1, w2, w4 and w7: all 105 positions and every wsnap word equal 891afd594's wl3. As predicted.
- **Corrupt-pointer arms at K15**:
  - x1-x3: p1 0x1d, p13 0x0, p15 1. As predicted.
  - The ids read 0x80000094 (at K16, 0xa0), which is 208 - 60: 60 records were released before the detection, as
    predicted.
  - The checksums (0x535c9b2521cadb5, ...cac97, ...c8b89) differ from xbase's and from K16's.
  - x4: equals xbase at p1 and p10-p15, checksum 0x915a34c62d5ffeac included.
- **sstc**: SUCCESS after 17,695 cycles. As predicted.
- **Regression, 57 tests**, against lane H's Sstc run:
  - 52 identical in exceptions, readings, retired counts and RVFI traces. As predicted.
  - The same 5 differ: crevint, -mt, -sh and crevsv-kill, -none. Their exceptions and retired counts are equal.
  - Against 2571e9cf5 (K16), the ids are equal in all five.
  - **MISS:** the table checksum is equal in only three of the five.
    - crevint-sh reads 0x13365444c5c1d4a9 (K16 0x1336544435c1d4a9).
    - crevsv-kill reads 0xf34f2c26741c75a6 (K16 0xf34f2dc8f40475a6).
  - Both are arms whose S handler writes the table between the stop and the restart:
    - CI_SHANDLER derives a record from o;
    - CS_KILL revokes a sibling of o.
  - The test's own pre-registration says this checksum depends on where the stop fell. b5b2-crevint.S's header
    records the CI_SHANDLER checksum as "recorded (they depend on the chunk the interrupt stopped after)". At K15 a
    stop falls at a different member than at K16.
  - The three arms whose handler changes no table word (crevint, -mt, crevsv-none) have equal checksums.
  - The miss is in my key, not in the RTL. Part 6 should have excluded the two handler-write arms.
  - The cycle readings move by +44 to +62 cycles (0.3-0.5 %).
- **crevcost**, against k15fix and 2571e9cf5:
  - ids and checksums equal K16's in all six arms; the timer twins' checksums are equal.
  - Accesses at 10k: 22,677. As predicted.
  - s10k walks: 1.074/n, against 1.074 +- 2 %. At K16 they were 1.872/n.
  - Cycles at 10k: 112.9 and 116.7 per node, which equal k15fix's. As predicted.
- **Verdict**: eb0eed044 passes every sim gate. The one miss is a key of mine that ignored the test's stated dependence.
  It goes to synthesis.

**Synthesis keys, Full: crevoke-sstc-exp eb0eed044 on b42c8c644.** These are written before the gate runs.
- Scope: a synthesis-only gate first (synth_design on the ariane_xilinx top, 40 GB guard), then the Full flow only on a
  pass.
- Defines: none; the file sets its own.
- Graded keys:
  1. Memory: the technology-mapping peak is within +- 505 MB of the base's 4,968.2 MB, and no single Vivado process
     goes above 9 GB.
  2. Loops: "Found timing loop" 0, Synth 8-326 0, check_timing 0 and LUTLP-1 0. Each check is run on a toy that must
     fire.
  3. Core LUT is at most 128,779: the base's 125,279, plus 1,000 for this change, plus the 2,500 floor.
- Reported, with the band written now:
  - capstone_sublet_life (base 5,756 LUT / 1,910 FF): FF +950..+1,250 and LUT +300..+1,500. The FF band is 15 x 63
    buffer bits plus index and state flops; the LUT band is a 15:1 read mux and the compare.
  - csr_regfile_i (base 4,491 LUT / 2,767 FF): FF +120..+200 and LUT +50..+400.
  - Every other module stays within +- 2,500. A larger move in a module the diff does not touch is re-homing, and is
    read by stem.
- Failure branch: if key 1 or 2 fails, record the partition and the loop members by stem, and run no full build.
- Full build, on a pass:
  - placed LUT 150,303 + 1,500 +- 3,000, and placed FF 68,506 + 1,300 +- 2,000;
  - routed with 0 errors, congestion at most level 5, loops 0;
  - WNS on clk_out1 inside b42c8c644's null band [-3.135, +4.345].
  - On a routing failure: record placed area and congestion windows, and no WNS.
- The result is an EXPERIMENT bitstream, not a seal; the lead's ask (b).

**Synthesis keys, Plain: sstc-plain c2733742c on rvbase 8db8f9cda, built alone.** These are written before the gate
runs.
- Diff against 8db8f9cda: 7 files, +49/-2. Lint (lane G) equals the base in every count and name: errors 0, LATCH 41,
  UNOPTFLAT 33, UNDRIVEN 26, UNUSEDSIGNAL 269.
- The hand-off waits on a CSR regression, run on c2733742c and on 8db8f9cda:
  - the rv64mi-p-* and rv64si-p-* riscv-tests;
  - predicted to pass on both trees, with identical RVFI traces, except where a test reads time, stimecmp, menvcfg or
    mip.STIP, and every such difference attributed by instruction.
- Graded keys:
  1. Memory: no single Vivado process above 9 GB. The technology-mapping peak is within 10 % of the base's, if synth
     has the base's on record. Otherwise the base 8db8f9cda gate runs first, as the control.
  2. Loops: "Found timing loop" headers equal the base's; no new member stem; Synth 8-326 equal to the base's.
  3. csr_regfile FF +120..+200 and LUT +50..+400; i_cva6 within +- 2,500 LUT of 46,968.
- Full build, on a pass: WNS inside +11.231 +- 3.74 = [+7.49, +14.97]. The band is the same width as Line B's null band.
  Placed LUT is within +- 3,000 of the base's; routed with 0 errors.

## Addendum 9, part 8 (2026-12-01 ~14:00Z): lane L's last arm, the Plain regression, the experiment's synthesis gate

**Lane L, cand-s64** (lev5-wt abf7b87cb plus the 100k testlist dirt; +SL_FWD1 +SL_SIM_KCHUNK=16 +SL_SIM_PWTLBN=64;
s100k), graded against part 4 as written:
- 124.8 cycles/n, walks 101,188 (1.012/n), accesses 225,009, L1D 0.990/n; ids 0x80000100 0x80000200 0x80000300;
  checksum 0x1c53590c08cecfb6.
- Against cand-s: cycles −0.3 % (key +-2 %, PASS); checksum equal (PASS); ids and accesses equal.
- **MISS** of part 4's "walks within +-5 %": 2.081 -> 1.012 (−51 %). Part 5 announced this miss before lane L read, and
  its restated "near 1.0 n" holds.
- Reading: at K16, 64 entries hold the chunk's 17 tags, so L2 removes the walks fix A added. K15 with 16 entries
  already reads 1.07 n at 10k, so L2 adds nothing to the experiment bitstream, which does not carry it.
- cand-c and cand-s (run from 09:48Z, first recorded here), against part 4: p1/p13/p15, ids, accesses (225,009 in 225,100 +- 1,100),
  cycles (c 120.2, s 125.2 per node) and c walks (0.004 n) as predicted. **MISS:** s walks 2.081 n against [0.95, 1.10]
  (announced by part 5), and 0.18 n above part 5's unbanded "near 1.9 n". Against base100: 0.685 contiguous, 0.548
  scattered.

**Plain, c2733742c against 8db8f9cda** (lanes P/P2):
- rv64mi-p-* and rv64si-p-* (16 tests): verdicts, cycles and RVFI traces identical in 16/16. The trace comparator fires
  on a one-character perturbation of one trace line.
- **MISS** of part 7's "predicted to pass on both trees": rv64mi-p-access and rv64mi-p-breakpoint fail at test 1
  (tohost 2) on both trees. That is the stock harness, not Sstc; the other 14 pass on both.
- claim-auditor: context SUPPORTED. The STCE override of mip_d is the last assignment (csr_regfile.sv:1828), and
  ariane_xilinx's mtime wiring is at :255/:771/:812. Both were spot-checked here.
  - Synthesis: plausible but unproven.
  - New caveats: STIP lags a stimecmp write by about 3 cycles; STIP stays pending when STCE is cleared; RV32 and RVH
    configurations are not handled (neither is a board configuration).
- Handed to synth with the base 8db8f9cda gate beside it (leffe has no rvbase record); both gates started 13:31Z.
- **Plain gate on leffe** (synth; c2733742c beside its control 8db8f9cda, synthesis finished 14:09Z):
  - Key 1, memory: mapping peak 3,631.9 MB against 3,622.1 (+0.27 %, inside 10 %). Largest single Vivado process
    8.57 GB on BOTH trees, so the change does not cause it, but it sits within 0.43 GB of the 9 GB alarm, noted for the
    next Plain build. Guard peaks 22.43 / 22.51 GB. PASS.
  - Key 2, loops: "Found timing loop" 0 against 0, Synth 8-326 0 against 0, no member stem; LUTLP-1 0 and check_timing
    0 loops on both gate dcps. Control: the S-10b dcp, same script and session, reads LUTLP-1 1 and 31 loops. PASS.
  - Key 3: csr_regfile_i LUT 4,119 -> 4,306 (+187, band +50..+400) and FF 2,176 -> 2,306 (+130, band +120..+200);
    i_cva6 47,284 -> 47,395 (+111, inside +- 2,500 of the base gate's own row, the reference named at hand-off). PASS.
  - Unchanged: retiming (95/159/1179/272 on both trees), IRO 7,066 -> 7,065, cache_subsystem 7,619 on both. Within the
    floor: TOP +111 LUT / +119 FF, ex_stage −245, issue +171, lsu −9.
  - The full build was launched at 14:10Z, graded by part 7's Plain keys: WNS in [+7.49, +14.97], placed LUT within
    +- 3,000 of the base's, 0 routing errors.
- **Plain full build c2733742c (leffe, exit 0, bitstream at 15:37Z, 1h27m). EXPERIMENT, not a seal.**
  - `.bit` 11,443,722 B, sha256 da682bcdd34e0ae4cf27d0b0d2d073885ea5c34fe321312a1d1ccf45971a157f. Tarball
    synth-c2733742c24a-exit0.tar.gz, sha256 d1671f530ccf2da19ccb5eaf41aaed3754582ef6228b7764b5be49b972ab58d5; its inner
    `.bit` hashes the same; PROVENANCE HEAD c2733742c24a. The rvbase tree has no collector script: the first collect exited
    127 having written nothing, and synth re-ran it with the Capstone tree's collector copied into the worktree (it reads
    the run and git only).
  - WNS: clk_out1 intra-clock +13.252 ns, TNS 0 (base +11.231, +2.02). Inside [+7.49, +14.97]. PASS. The design-wide
    worst is +0.177 on mem_refclk (the MIG clock, not the core's); clk_pll_i -> clk_out1 +4.192; 0 failing endpoints.
  - Placed LUT 72,131 against the base's 71,991 (+140; the base figure is the routed report, the seal directory has no
    placed one), FF 42,825 against 42,706 (+119). PASS.
  - Routing: 109,122 nets, 0 with routing errors. PASS. Congestion: placer max level 2; the router reported no
    effective-congestion block; Route 35-447 0.
  - Loops: found_loop 0, Synth 8-326 0, routed check_timing 0, routed LUTLP-1 0.
  - Synthesis: TM peak 3,625.5 MB, retiming 95/159/1179/272 (identical to both gates), guard peak 22.41 GB, largest
    process 8.57 GB (as on both gates).
  - Verdict: PASS on all three keys.
  - **Sealed as a NAMED experiment seal** (runtime, the semantics owner, 2026-12-01 ~15:45Z: the lead's word for the
    levers and Sstc is "try it, but measure it, every time", and the bitstream for a pre-registered measurement session
    is delegated; what still needs the lead is a change of a CAMPAIGN seal, and this is none). The registry's default and
    fallbacks do not change, and it runs only where a pre-registration names it.
    - `caplifive_rvbase-matched-ic32k-dtlb64-sstc_c2733742c.bit` in the board's bitstream directory, mode 444. It was
      copied from the synthesis host and its sha256 recomputed here: da682bcdd34e0ae4…a157f, equal to the host's own
      hash and to the tarball's inner `.bit`.
    - The tarball (hash checked) and SEAL.txt are in `/mnt/hdd/<user>/synth/pls-c2733742c-full-out`. This is a manual
      seal, as 8db8f9cda's was: the riscv-base tree has no collector.

**Full, eb0eed044: synthesis-only gate on leffe** (synth; started 12:10Z under synth-guard 40 GB with a 9 GB
single-process alarm). The base gate ran on apollo (b42c8c644, 2026-11-25), so the host is a stated variable:
- Key 1, memory: technology-mapping peak 5,250.9 MB against 4,968.2 (+282.7, band +- 505); largest single Vivado
  process 4.68 GB; guard peak 22.0 GB. PASS.
- Key 2, loops: "Found timing loop" 0, Synth 8-326 0, check_timing 0, LUTLP-1 0. Control: the S-10b dcp under the same
  script reads LUTLP-1 1 and 31 loops. PASS.
- Key 3, core LUT: 126,949 against 125,279 (+1,670), at most 128,779. PASS.
- Reported rows, against the base gate's post-synth utilization report (read here):

| row | base LUT / FF | gate LUT / FF | delta | band |
|---|---|---|---|---|
| rev_node (capstone_sublet_life) | 5,756 / 1,910 | 5,027 / 2,869 | −729 / +959 | LUT +300..+1,500 **MISS (below)**; FF +950..+1,250 in |
| csr_regfile_i | 4,491 / 2,767 | 4,611 / 2,896 | +120 / +129 | both in |
| TOP | 152,278 | 153,958 | +1,680 | |
| ex_stage_i | 46,644 | 50,699 | +4,055 | |
| issue_stage_i (IRO) | 52,529 (35,569) | 50,327 (31,987) | −2,202 (−3,582) | |
| ex + issue | 99,173 | 101,026 | +1,853 | +- 2,500 by stem |
| dyn_unit (own) | 2,754 (838) | 6,694 (567) | +3,940 (−271) | outside +- 2,500 |
| dyn_unit/_spawn_0 (capstone_load_syncer) | 1,825 / 265 | 6,044 / 265 | +4,219 / 0 | |
| lsu_i | 25,470 | 26,206 | +736 | |
| i_cache_subsystem | 19,211 | 19,260 | +49 | |

  - dyn_unit and the load syncer are not in the diff, whose 8 files are sublet_life, csr_regfile, cva6, riscv_pkg,
    clint, ariane_xilinx, ariane and the testbench. The growth is LUT only, with the syncer's flops unchanged, while IRO
    shrank by 3,582 in the same gate. By the rule written before the gate, this is re-homing.
  - **The sublet_life LUT miss is re-homing, not pruning.** It was read from a stem census, which counts every primitive
    cell under rev_node by name stem. The base is b42c8c644's full-build post-synth dcp on apollo, whose rev_node row
    equals the gate report's base row. The gate is eb0eed044's gate dcp, run by synth with the same scripts.
    - First candidate, REFUTED: pruning of the saved-position path. Under SL_FWD1 a CREVOKE goes to S_KF_R and never to
      S_KV_TR, and use_sv requires OP_KILL. But the sv_* flops are present on both sides (gate: sv_t_q 31, sv_stop_q 31,
      sv_tgen_q 32, sv_v_q 1, sv_key_q 45; base the same).
    - Base 9,295 cells (6,909 LUT cells, 1,910 FF); gate 9,679 (6,203 LUT cells, 2,869 FF). The FF totals equal the
      utilization rows. The method's control: fb_slot_q reads 0 on the base and 465 = 15 x 31 on the gate.
    - In the base, 2,091 LUT cells under rev_node are named for the SCOREBOARD's mem_q: sbe.cap_result 1,908, sbe.ex 167,
      valid 10, result 6. sublet_life has no mem_q (scoreboard.sv:111). The gate has 1. That is foreign logic that
      synthesis had homed into rev_node on the base and homes elsewhere on the gate.
    - Without mem_q, rev_node's LUT cells grow 4,818 -> 6,202 (+1,384). The new L3 stems are all present: fb_gen_q
      (480 FF), fb_slot_q (465 FF), nx_q, rix_q, pexp_q, rend_q, inplace_q and fi_q.
    - The state register changed encoding, from FSM_onehot_st_q (65 FF, 1,482 LUT cells) to FSM_sequential_st_q (28 FF,
      1,311). The enum widened from 6 to 7 bits with L3's 7 states. That is FF −37, which is why FF +959 sits at the
      bottom of its band.
    - No other stem lost more than 154 LUT cells (rsp_pend_q, a naming stem). Nothing of sublet_life's own logic is
      missing by name.
    - Units: LUT cells, not the report's LUTs (a LUT6_2 pair counts once there), so the +1,384 is not on the band's
      scale.
    - The board session keeps the functional gates (#3-#11 of the kit's PREREG) regardless: they check by function what
      a census only checks by name.
- Gate verdict: PASS on all three keys. The full build was launched at 13:34Z on leffe under its guards, and is graded
  against part 7's full-build keys.
- **Full build eb0eed044 (leffe, exit 0, bitstream at 16:36Z, 3h02m): PASS on every key.** The kit's README build
  record has the table.
  - Placed LUT 151,814 against 151,803 +- 3,000; FF 69,851 against 69,806 +- 2,000.
  - Routing: 0 errors; congestion at most level 3; loops 0 on all four counters.
  - WNS clk_out1 +2.261 ns, inside [-3.135, +4.345].
  - **Sealed as a NAMED experiment** on the same ruling as Plain's: `caplifive_…-r80-r77-crevx-sstc_eb0eed044.bit`,
    sha256 3e1a57b06efd52cd…07ba, recomputed here.
  - The registry's default and fallbacks do not change.
- **The 100k image sims on eb0eed044** (exkit3, clean, time_out 90M), the kit images byte-compared:
  - c100k: 120.3 cycles/n, walks 0.004 n, accesses 2.267 n, ids 0x80000007/8/9, checksum 0xc88f880d32cb97b5;
  - s100k: 125.2 cycles/n, walks 1.128 n, accesses 2.267 n, ids 0x80000100/200/300, checksum 0x1c53590c08cecfb6
    (= cand-s64's);
  - against base100: 0.686 contiguous and 0.548 scattered, the in-tree K16 ratios.
  - These fill the kit PREREG's 100k checksums and its p3 and p4 bands. The cost per node is an expected value only:
    whether sim's ratio transfers to silicon is the reading.
- **The functional-gate images on eb0eed044** (exkit4, clean): crevx1-4 and crevwin-w0/1/2/4/7 equal the in-tree gates.
  - x1-x3: ids 0x80000094 and their checksums; x4 = xbase.
  - The window arms: every position, including the stop-dependent ones and p21 7 7 7 8 9.
  - The kit's PREREG takes them as its E vectors. Cycles, walks and L1D are recorded only: a walk count of 1-2
    depends on the record-TLB contents an earlier image leaves.
- **The moved-stop control:**
  - First cut (CW_TICK 48/160): VOID. The stop stayed at the first chunk boundary, because the test's linear re-arm
    lands there for any delay shorter than a chunk.
  - Second cut (CW_TICK 300/700/1400): the stop moved. B was released at the window's entry and a_1 was live, so at
    least two chunks were released.
  - Every property position equals the default's, so the window property holds at a second stop position. That is one
    moved position, not a sweep.
- **The kit's grader**, crevx-grade.py, with a self-test:
  - the sims' vectors pass;
  - 14 perturbations each MISS or VOID with the right verdict line;
  - a different stop position passes;
  - an empty session reads NO DATA.
- sstc-board and the optional pre-flash run on b42c8c644 are functional gates too (runtime's (d)).
- Runtime's b5b2-sstc-full is chained after the session on the same seal and is skipped on any functional-gate miss.
- **Post-route census** (runtime's request "if the full build keeps -729"; it does). This compares the two routed
  hierarchical reports:
  - rev_node 5,750 -> 5,012 (-738);
  - _spawn_0 1,821 -> 6,037;
  - IRO 35,381 -> 31,829;
  - scoreboard 16,947 -> 18,324;
  - core 124,710 -> 126,284 (+1,574).
  The census dumps rev_node's cells from both routed dcps (base: b42c8c644's seal worktree, its .bit = the seal's
  sha256; experiment: the cxs tarball), on apollo under vivado-guard 16 GB (peak 2.77 GB each), with census/dump.tcl
  and stem.py. The result, in census/diff-routed.txt:
  - base 9,294 cells (6,907 LUT), experiment 9,679 (6,202 LUT);
  - mem_q 2,091 -> 1 LUT;
  - FSM one-hot (1,482 LUT / 65 FF) -> sequential (1,311 / 28);
  - every L3 stem present.
  - Every stem's LUT and FF deltas equal the synthesis-stage census's (census/diff.txt; 80 against 79 stems), except
    wbuffer_q, which moved -1 LUT at synthesis and 0 after routing. fb_slot_q's +465 FF is among the equal rows.
  - Instrument note: stem.py's two-dump mode printed only the 60 rows with the largest LUT delta. The first routed diff
    therefore omitted FF-only stems such as fb_slot_q. The cross-check against the synthesis-stage table caught it,
    and stem.py now prints every moved stem. The earlier tables are unaffected: the synthesis-stage diff came from
    tabdiff.py over synth's full tables, and the base table from stem.py's single-dump mode, which never truncated.
  So the -729 is the same re-homing after routing; no logic was pruned between synthesis and route.

## Addendum 9, part 9 (2026-12-02 ~05:20Z): the crevoke-sstc-exp board session read: ALL PASS, and the cost on silicon

The session ran on board 3 at 05:00-05:19Z on 2 Dec, ahead of the 5 Dec slot. It is cx-b3-20261201T1830, from the kit's
PREREG at 240fc0d787e2. The kit README's board record has the full table, and `board-b3-20261202-grade.txt` the grader's
output.

- **Every functional gate read** (the session checks):
  - the pre-flash control on b42c8c644 fails at check 9 (`0xbad 0x9`);
  - Sstc on eb0eed044 passes (`0x600d 0xd 0x2`);
  - crevx1-4 equal the sim at every E position: the corrupt-pointer arms detect, with ids and checksums exact;
  - crevwin-w0/1/2/4/7 hold the window property at every stop-dependent position;
  - the control is exact.
  - The rtl lane graded from the raw captures, and the board lane's orchestrator ran the same grader with the same
    output. The 21 image hashes equal the kits'. The resident name was read back after the flash and after the loads.
- **The cost transfers better than sim predicted.**
  - Per node, CREVOKE costs 40.8 / 41.2 cycles contiguous (100k / 450k) against b42c8c644's 70.4 / 71.0. That is a
    ratio of 0.58; sim's was 0.686.
  - Scattered it costs 47.1 / 47.6 against 107.5 / 108.2. That is a ratio of 0.44; sim's was 0.548.
  - Accesses are 2.267 n, against 4.08 n on b42c8c644. Scattered walks are 1.13 n, against 3.03 n.
  - The checksums are exact, and the timer twins pair 4 of 4 at -0.14 % to +0.24 %.
  - Both ratios lie inside the PREREG's 0.5x-1.5x of sim, so no out-of-band report is owed.
  - Not attributed: why silicon's ratio is about 0.8x of sim's. One candidate is sim's memory delay, which overweights
    the old path's extra accesses; it is untested here.
- **Chaining:** eb0eed044 stayed resident for the runtime lane's b5b2-sstc-full, which the PREREG chained on the first line.
- **Status:** eb0eed044 remains a NAMED experiment seal. The registry's default and fallbacks are unchanged. Making L3
  part of a campaign seal is the lead's decision, and these readings are the input to it.
