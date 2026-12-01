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
