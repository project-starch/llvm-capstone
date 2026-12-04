# A second-level verdict cache (L2, 1024 sets x 8 ways, BRAM) behind the LSU's 64x4: design note (rtl lane, 2026-12-04)

*For the seal after the eb0eed044 bitstream (2026-12-04-next-bitstream-eb0.md, where it is OUT). A design note, not a
pre-registration. Nothing here is built or simulated yet.*

## The lever, priced as a second level

**The model reading.** The source is the rtl lane's message to the runtime lane of 2026-12-03, committed here as
`l2-verdict-cache-2026-12-04/`.
- Tool: rcm-lb-dc-thin (binary sha16 2a1ce39459011d3a).
- Trace: mcf's ic7 trace, with every timer tick's namespace flush thinned away (`--thin 4000000000:3999999999`). That
  stands for the kernel-Sstc case, where ticks never enter M.

| geometry | LB probes (misses) | removed_lb against today's 64x4 | its cold fraction |
|---|---:|---:|---:|
| 256x4 | 172,331,010 | 8,405,436 | 0.876 |
| 1024x4 | 55,327,898 | 125,169,939 | 0.991 |
| **1024x8** | **667,282** | **179,794,395** | **0.994** |

Today's 64x4 misses 180,461,677 times. 1024x8 keeps all but 667,282 of them.

**The two prices.** The README's BUILD line is 1 % of mcf's 165.03 G cycles, which is n ≥ 40,849,010 removed misses at
the all-cold price.
- 40.4 cycles per miss, all-cold, and 15.6 warm (b42c8c644 silicon's cold-minus-warm pair). Both are the whole price
  of an L1 miss: the R-43 replay plus the rev-node probe's record read.
- At 40.4 a **first-level** 1024x8 removes 4.40 % (4.4x the line), and 1.70 % at the warm price.
- A **second level** removes only the probe's record read. The L1 miss still marks the access, and commit still waits
  and refetches.
  - The replay alone, r, is at most 15.6, because a warm miss is replay plus a warm walk.
  - So a cold miss that hits in the L2 saves at least 40.4 − 15.6 − 2 (the BRAM read) = **22.8 cycles**.

| replay cost r | saving per removed cold miss | cycles (× 0.994 × 179.8 M) | share of 165.03 G | against the line |
|---|---:|---:|---:|---:|
| 15.6 (the bound) | 22.8 | 4.07 G | 2.47 % | **2.47x** |
| 12 (ids55-era estimate) | 26.4 | 4.72 G | 2.86 % | 2.86x |
| 0 (ceiling) | 38.4 | 6.86 G | 4.16 % | 4.16x |

**The second level clears the line by at least 2.47x on mcf.** It gives up about 40 % of the first level's lever, and
in exchange stays off the cap_exception path, the dominant slack term (see "Why not a first level" below).

**Conditions.**
- The kernel must use Sstc. The SBI timer path still flushes the namespace every tick, which empties the L2 as it
  empties the L1. Then the twin's unthinned runs apply (NO BUILD, a7038b49974f).
- The cold fraction is the twin's D$ model, not silicon's.
- This is mcf only; perlbench and gcc have not been modelled at 1024x8 without ticks.
- An L2 hit must clear the probe-pending flag, so commit's wait is the BRAM read and not the walk.

## Where it sits (the R-43 probe path, not the check path)

Today (load_store_unit.sv, R-35 + R-43): on an L1 verdict-cache miss, the access takes the internal replay cause, and
`rvc_pend_q` / `rvc_pend_id_q` launch a probe (`rvc_probe_valid_o`) to the lifetime unit. The unit reads the record,
and its read tap (`revnode_rdfill_*`) installs the id into the L1 and sets the one-entry ALLOW record. Commit waits on
`rvc_probe_pending_o` and refetches.

With the L2:
1. **Lookup.** When `rvc_pend_q` rises, the L2 reads set `pend_id[9:0]` (port A, registered output).
2. **Hit, the next cycle:** the tag equals the full 63-bit id, the entry is valid, its node is live, and no hazard
   applies (below). Then:
   - the hit goes to the L1's install arbiter as a third install source, after the write tap and the read tap;
   - it sets the ALLOW record exactly as a live read-tap resolution does;
   - it clears `rvc_pend_q`;
   - no probe is sent.
3. **Miss:** the probe goes to the lifetime unit as today, one cycle later.
4. **Fills.** The read tap and the write tap install into the L2 as well as the L1 (port B), with the same born-dead
   rule. The L2 is filled only by observing the lifetime unit's own traffic, never by an access. This is R-35's first
   principle, unchanged: absence of evidence is never permission.

Nothing new feeds `cap_exception`, the MMU flop or the load unit's request path. The L2's outputs reach only:
- the L1's install arbiter (which already has two sources);
- the ALLOW record;
- `rvc_pend_q`.

All three are registered state that the check reads a cycle later.

## Structure and its safety rules

**Geometry.** 1024 sets × 8 ways. The set is id[9:0], index bits only, for the reason the L1 states: an
invalidation broadcast carries only the index, so every generation of an index must land in the same set.
- The tag is id[62:10], 53 bits.
- **Tags:** 8 × 53 = 424 bits × 1,024 rows, in BRAM: 12 RAMB36 (1,024 × 36 each).
- **State:** per way, occ and nodeval (16 bits a set) in one RAMB18, plus a 3-bit round-robin victim per set (3 Kb,
  LUTRAM).
- Against the next bitstream's estimated ~163 of 445 RAMB36 (64-byte I$ lines included), that is about 13 more.

Every safety rule of the L1, and how the BRAM form keeps it:

| L1 rule (load_store_unit.sv) | L2 form |
|---|---|
| positive only; reset empty | the occ row is cleared by the sweep below at reset; lookups are disabled until the sweep ends |
| namespace flush empties it (`revnode_ns_flush_i`) | the flush disables the L2 and starts a 1,024-cycle sweep writing occ = 0 in every set. A disabled L2 misses, so every miss goes to the probe: slower, never permissive. Under Sstc a flush is a context edge, not a tick |
| index-only invalidation hits one set | read-modify-write on port B: read the set, compare the 8 ways' stored index with the broadcast's, write nodeval = 0 on the match. Two cycles |
| invalidate wins over install; born-dead | port B serializes invalidations ahead of installs. An install whose index equals a pending or same-cycle invalidation is written with nodeval = 0, as the L1 does |
| the occ qualifier on every tag read | every hit and every way match is ANDed with occ, read in the same row |
| same-cycle invalidation (`rvc_inv_now`) | **hazard rule:** a lookup whose index equals any invalidation or install in flight on port B (at most 2 deep), or whose set is being swept, returns MISS. Fail-closed: the probe answers instead |
| no lost invalidation | a 4-deep invalidation FIFO in front of port B; installs are dropped while it is non-empty (a dropped install is a later miss). **On FIFO overflow the L2 disables itself and sweeps**, so no invalidation can be lost |

The overflow-to-sweep rule is what makes the BRAM form safe without bounding the lifetime unit's write rate. One-pass
CREVOKE (L3) writes records back to back, and the L2 can always give up its contents rather than miss a write.

**Why not a first level.**
- A 1024x8 first level needs its BRAM address one cycle before the check. That means launching the lookup from the
  operand's id at issue, and putting a BRAM output into the cap_exception cone.
- That cone is where R-43's first version (a combinational gate, WNS −24.5) and R-35's register crossbar (+22,689
  LUTs) both failed.
- The extra 1.9x over the L2 is not worth reopening it on a core with +0.8 to +2.3 ns of slack.

## Verification plan (before any synthesis)

1. **The L1's own arms, unchanged:** r43-evict-live and the R-35/R-43 directed set, which must read the same values
   with the L2 on.
2. **Mutant controls, each of which must fail at least one arm:**
   - the occ qualifier dropped;
   - born-dead dropped;
   - the hazard rule dropped;
   - the sweep skipped on a namespace flush (as `NS_SIM_NOFLUSH` does for the L1);
   - the FIFO overflow ignored.
3. **New arms:**
   - **an L2 hit:** evict an id from the L1 with 4+ same-set ids, keep it in the L2, re-access it, and read no probe
     (SUP_TRACE) and a live verdict;
   - **an invalidation of an L2-resident, L1-evicted id:** REVOKE, then re-access it and read cause 25;
   - **the same-index hazard:** a lookup in the cycle of the invalidation's read-modify-write;
   - **overflow:** a one-pass CREVOKE chunk of 15 writes while a lookup stream runs, reading the sweep and no false
     allow;
   - **a namespace edge** (srevroot write) between fill and lookup: miss, then probe.
4. Then the b5b2 list, the 95-test sweep (values and RVFI against nb-full), the crevx and crevwin functional arms,
   lint, and the claim-auditor aimed at the hazard rule and the sweep.
5. A synthesis-only gate: RAMB36 +13 ± 1, LSU LUT about +600 ± 400, no new loop, and the L2's cells off the worst 500
   (with a control).

**Silicon reading.** A new HPM event for L2 hits (the next free number after 33). On mcf under Sstc, ev23 (replays)
stays about where it is, while ev29 (walks), ev31 and the cycles per replay fall. The nb-full first boot's ev23, ev29
and ev31 give the before-picture.
