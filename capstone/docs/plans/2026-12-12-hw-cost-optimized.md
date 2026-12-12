# Hardware cost and the lifetime-check path on Optimized (Dec 11): facts for the paper's Table 4 and its Lookup paragraph (2026-12-12)

*rtl lane, at the runtime lane's request (paper PR #23). These are facts with sources. The paper is not touched, and the
wording is the lead's. The method is the one in `2026-11-26-hw-cost-lineb.md`: the same reports, the same parser and
the same assignment rule.*

## The builds and their reports

| arm | seal | report (routed, `report_utilization -hierarchical`) |
|---|---|---|
| CVA6, the paper's Table 4 column | 8db8f9cda | as in 2026-11-26 (`rvbm-8db8f9cda-full`) |
| Plain, the SPEC arm since Dec 7 | 02aef4d75 | `synth-02aef4d75a17-exit0.tar.gz`, `reports/ariane.utilization.rpt` (2026-12-04) |
| Full, Optimized (Dec 11) | vc4k e4040462f | synth host `capstone-vc4k/corev_apu/fpga/reports/ariane.utilization.rpt` (2026-12-09 21:48Z, 13 s before the `.bit`; HEAD e4040462f) |
| Full, Dec 7 | nb-full 8b8bb0ae8 | `synth-8b8bb0ae8e9e-exit0.tar.gz`, same path |
| +Spatial, both | nb-spatial 282cbfa6b | `synth-282cbfa6b46c-exit0.tar.gz`, same path |

The tarballs are under `/mnt/hdd/<user>/synth/<arm>-full-out/`. Every report reads "Design State : Routed".

**+Spatial needs no vc4k build.** On nb-spatial the verdict array is dead logic, and in simulation vc4k-spatial is
cycle-identical to nb-spatial on 195 of 195 tests. See `2026-12-09-vc4k-seal.md`, "Readings: vc4k-spatial".

**02aef4d75 is not the paper's CVA6 column.**
- It is 8db8f9cda plus two changes:
  - Sstc and the time CSR (fe94fc708, 82e942f88, c2733742c);
  - 64-byte I-cache lines (`CVA6ConfigIcacheLineWidth` 128 → 512, 02aef4d75).
- The I-cache goes from 24 to 72 RAMB36. That is the whole core block-RAM difference: 50 against 98.

## Table 4's rows

Core = the cva6 instance. Block RAMs are RAMB36 plus half of each RAMB18, which is the table's own rule.

| resource | CVA6 8db8f9cda | Plain 02aef4d75 | Full vc4k e4040462f | +Spatial 282cbfa6b | Full Dec 7 8b8bb0ae8 |
|---|---:|---:|---:|---:|---:|
| core LUTs | 46,968 | 48,188 | 143,810 | 116,954 | 126,101 |
| core flip-flops | 20,684 | 21,219 | 55,134 | 42,237 | 48,257 |
| core block RAMs (36 Kb) | 50 | 98 | 164 + 2/2 = 165 | 148 + 2/2 = 149 | 149 |
| core DSP blocks | 27 | 27 | 27 | 27 | 27 |
| design LUTs | 71,991 | 73,251 | 169,461 | 142,646 | 151,801 |

Ratios:

| ratio | to CVA6 8db8f9cda | to Plain 02aef4d75 |
|---|---|---|
| Full vc4k, core LUT | **3.06** | **2.98** |
| Full vc4k, core FF | 2.67 | 2.60 |
| Full vc4k, core BRAM | 3.30 | 1.68 |
| Full vc4k, design LUT | 2.35 | 2.31 |
| +Spatial, core LUT | **2.49** | **2.43** |
| +Spatial, core FF | 2.04 | 1.99 |
| +Spatial, core BRAM | 2.98 | 1.52 |
| +Spatial, design LUT | 1.98 | 1.95 |
| Full Dec 7, core LUT | 2.68 | 2.62 |

For comparison, P1 in the paper is 3.44x, against 8db8f9cda. The 2026-11-26 readings were b42c8c644 at 2.655x and
14f2ef81a at 2.457x, also against 8db8f9cda.

## The unit split, the paper's rule, against 02aef4d75

Each row is the arm's routed LUTs minus Plain's, module by module, assigned by the rule in `2026-11-26-hw-cost-lineb.md`.

| row | P1 (paper) | Full vc4k | +Spatial | Full Dec 7 |
|---|---:|---:|---:|---:|
| spatial datapath and bounds | 55,363 | 53,692 (FF +14,193) | 58,496 (FF +14,072) | 52,260 |
| lifetimes: lifetime unit + ex_stage own (walker, record TLB) | 7,943 | 7,717 (FF +7,449) | 1,527 (FF +3,190) | 7,909 |
| mixed LSU check + dyn_unit, **including the verdict array** | 10,612 | 28,063 (FF +10,775, +16 RAMB36) | 2,124 (FF +2,253) | 12,452 |
| dom_switcher | 11,077 | 0: no instance | 0 | 0 |
| mixed csr_regfile | 22,676 | 132 (FF +593) | 134 | 38 |
| tag path, wt_axi_adapter | 4,325, +48 RAMB36 +2 RAMB18 | 3,942, +50 RAMB36 +2 RAMB18 | 3,939, same BRAM | 3,954, same BRAM |
| counters / debug | 480 | 19 | 31 | 26 |
| stock units (the rest) | 3,128 | 2,268 | 2,749 | 1,506 |
| rows sum (core delta) | 115,604 (114,634) | 95,833 (95,622) | 69,000 (68,766) | 78,145 (77,913) |

**The verdict array, in place of the record-cache row.**
- The array has no module of its own. It is load_store_unit's own logic, `ex_stage_i/lsu_i/(lsu_i)`.

| arm | own LUT | own FF | RAMB36 | LUTRAM |
|---|---:|---:|---:|---:|
| Plain | 0 | 0 | 0 | 0 |
| +Spatial (array dead) | 294 | 994 | 0 | 0 |
| Full Dec 7 (64 × 4) | 2,841 | 1,882 | 0 | 1,008 |
| Full vc4k (1024 × 4) | 18,765 | 9,516 | 16 | 32 |

- **vc4k minus +Spatial:** 18,471 LUT, 8,522 FF and 16 RAMB36. This is the verdict path as a whole: the array, the
  miss probe, the replay marker and the ALLOW and DEAD records.
- **vc4k minus Dec 7:** +15,924 LUT, +7,634 FF and +16 RAMB36. This is the cost of going from 256 ids to 4,096.
- **Where the cost sits** (the seal record's G3 and G4):
  - The 16 RAMB36 are the tags: 8 for the full-id L copy, and 4 each for the index-only F and R copies.
  - The FF are the occ and nodeval bits, 4,096 each, kept in flops so that a reset or flush clears them.
  - The LUTs are those flops' write logic and the 1024:1 read paths.
- In the split above, the "mixed LSU + dyn_unit" row includes the array. Without it, that row is 28,063 − 18,471 =
  9,592.

## Lookup on Line B (nb-full → vc4k): what a lifetime check does

All lines are capstone-ariane e4040462f. `lsu` is `core/load_store_unit.sv`; `ex` is `core/ex_stage.sv`.

- **There is no record cache.** Line B caches VERDICTS (id → live), not records.
  - The records are read and written by the lifetime unit through the L1 D-cache:
    - port 2 is the record read (`core/cva6.sv:2580`);
    - port 3 is the record write, which yields to the LSU's own store (`cva6.sv:2581-2582`).
  - The D-cache is 32 KiB, 8-way, with 16-byte lines (`core/include/capstone_cv64a6_imafdc_sv39_config_pkg.sv:127-129`).
  - A record is 128 bits, two words (`core/capstone_sublet_life.sv:9-13`).
- **Verdict array geometry:** 1024 sets × 4 ways = 4,096 ids (`lsu:315-318`).
  - Each way has three block-RAM tag copies (`lsu:1396-1399`):
    - `mem_l`, the full id, `cap_id_t`;
    - `mem_f` and `mem_r`, index only.
  - occ and nodeval are flops, 4,096 bits each (`lsu:333-334`).
  - The victim is chosen round-robin per set, from distributed RAM (`lsu:1446-1448`, `:1479`).
- **One cycle ahead.** The L copy is addressed with the set of the NEXT cycle's access (`lsu:1387`), which is either
  lsu_bypass's next head or the issue stage's rs1. It is read into `rd_l_q` (`lsu:1405`).
  - A wrong prediction is fail-closed: a hit needs `rvc_lu_rd_ok`, meaning the set read equals the set looked up
    (`lsu:1570`).
  - A single write-bypass record makes the early read exact (the comment at `lsu:1340-1370`).
- **The lookup:** a hit needs occ, `rvc_lu_rd_ok` and the full-id tag compare. The verdict is that entry's nodeval
  (`lsu:1567-1573`). The set comes from the id's low 10 bits (`lsu:1606`).
- **How the array is filled.** It is filled only by observing the lifetime unit's own traffic, never by the access itself:
  - a record WRITE with live = 1 installs `{generation, slot}` (`ex:2615-2622`, fill tap);
  - a record READ installs the id it reads as live or dead (`ex:2652-2673`, read tap);
  - the two install selects are at `lsu:1624-1627`.
  - A record write with live = 0 invalidates every cached verdict of that slot (`lsu:1628`, `:1547-1555`). In the
    same cycle it also denies an access to that slot (`lsu:1597-1601`).
  - The unit's write channel carries this live bit (`capstone_sublet_life.sv:30-31`).
- **The miss path:**
  1. A miss marks the access with the internal replay cause `CAPSTONE_RVC_REPLAY_CAUSE` (`lsu:1755`, plain accesses;
     `lsu:1857`, LDC/STC).
  2. A probe of the slot goes to the lifetime unit (`lsu:1969-1971`; the `rvc_probe` block at `lsu:2102`).
  3. Commit waits until `rvc_probe_pending` clears, then flushes and re-fetches the same pc (`core/commit_stage.sv:961-967`).
  4. The probe's record read passes the read tap and installs the verdict, so the re-executed access hits.
  5. HPM event 23 counts these replays (`core/perf_counters.sv:141`).
- **Record TLB:** 16 entries (`ex:2250`).
  - Each entry is tagged with slot[30:8], a record page of 256 records, and holds that page's physical address
    [55:12] (`ex:2274-2277`).
  - The lookup is at `ex:2321-2327`. Replacement is round-robin (`ex:2428-2430`).
  - A miss is three dependent reads: a root entry, then two directory levels (`ex:2229-2237`).
  - The walker sits on the lifetime unit's two D-cache ports, outside the unit (`ex:2238-2240`).
  - HPM events 29-31 count walks, walk cycles and record accesses (`perf_counters.sv:147-149`).
- **Do allocation and release update through the same structure?** Partly:
  - Records: yes. CDERIVE, CRENEW, CREVOKE and CSMINT's record all go through the lifetime unit and the same D-cache
    ports and record TLB as a check's probe (`capstone_sublet_life.sv:15-26`).
  - Verdicts: not as a write-through cache. The verdict array snoops those record writes. A release (live = 0)
    invalidates the slot's cached verdicts, and an allocation (live = 1) installs the new id.
- **Context switch.**
  - The verdict array empties when `srevroot` changes, on the namespace-flush strobe, or after a dropped walker write
    (`ex:1921`, used at `lsu:1517-1521`).
  - The record TLB empties on the namespace flush (`ex:2435-2437`).
  - A switch waits for the record update in progress. The unit's copy of `srevroot` samples the CSR only in a cycle
    with no lifetime operation, request or walk in flight (`rev_busy`, `ex:1887`; sampling at `ex:1896-1899`). An
    accepted request runs to its end, and a flush does not cancel it (`capstone_sublet_life.sv:32-33`). So the paper's
    "completes any record update in progress, and clears both caches" holds, with "both caches" read as the verdict
    array and the record TLB.

## Clock and caches on the vc4k seal

- **Clock:** `clk_out1_xlnx_clk_gen` has a waveform of {0.000 20.000}, a 40 ns period, so 25 MHz. This is read from
  vc4k's `ariane_xilinx_timing_summary_routed.rpt` on the synth host. Plain 02aef4d75 reads `period=40.000ns`. So
  \evalFpgaClockMHz = 25 holds.
- **Caches:** the same on vc4k e4040462f, nb-spatial 282cbfa6b and Plain 02aef4d75.

  | | I-cache | D-cache | DTLB | ITLB |
  |---|---|---|---|---|
  | size | 32 KiB | 32 KiB | 64 entries | 16 entries |
  | ways | 8 | 8 | | |
  | line | 64 B (512-bit) | 16 B (128-bit) | | |

  - Sources:
    - capstone_cv64a6_imafdc_sv39_config_pkg.sv:124-129 on both Capstone seals;
    - baseline_cv64a6_imafdc_sv39_config_pkg.sv on 02aef4d75.
  - The paper's \evalHwIcacheKiB 32, eight-way and \evalHwDtlbEntries 64 match.
  - Table 4's CVA6 column (8db8f9cda) has 16-byte I-cache lines. Plain 02aef4d75 has 64-byte lines.

## A fact for the release description: nb-full and vc4k compile the one-pass CREVOKE (L3)

- `core/capstone_sublet_life.sv:68-76` defines `SL_FWD1` and `SL_SIM_KCHUNK 15` unless `SL_EXP_L3_OFF` is set.
  - Nothing in e4040462f, 8b8bb0ae8 or their build sets it.
  - It arrived with eb0eed044, the CREVOKE experiment seal, which is nb-full's base
    (`2026-12-04-next-bitstream-eb0.md:14`).
  - b42c8c644 does not have it.
- The file's own header (`:58-66`) lists the divergences from the reference that were accepted "for this experiment
  only":
  - records are released in list order;
  - a PARTIAL stop can leave live records under a released ancestor until the restart;
  - checks happen per chunk.
- `2026-12-01-crevoke-levers.md:612` says a campaign seal with L3 needs a separate ruling. `2026-12-04-next-bitstream-eb0.md:228`
  calls every seal on this base a named experiment. Whether Optimized's Full arm is cited with L3 is therefore a call for
  the semantics owner and the lead.
  - The L3-off build exists: nb-full-nol3, 1013fb95f (`2026-12-09-nb-full-nol3.md`).
  - +Spatial is unaffected: L3 sits inside the stubbed unit.
