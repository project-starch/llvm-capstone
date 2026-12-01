# crevoke-sstc-exp: the EXPERIMENTAL Full bitstream (CREVOKE one-pass L3 + Sstc), 2026-12-01

**Not a campaign seal.** It is a named experiment seal (registry: `docs/ref/board-bitstream-default.md`), an experiment bitstream built at the project lead's ask: the CREVOKE levers and Sstc batched
into one Full build, for a short bare crevcost board session. The semantics owner (the runtime lane) ruled that its
divergences are acceptable for this bitstream only. A campaign seal that carries L3 needs a separate ruling after the
numbers.

- RTL: capstone-ariane `crevoke-sstc-exp` eb0eed044, on the Line B Full seal b42c8c644. The diff is 8 files in core and
  corev_apu, +193/-5.
- Pre-registration, readings and keys: llvm-capstone `land/rtl-crevoke-levers`, `capstone/docs/plans/2026-12-01-crevoke-levers.md`,
  Addenda 1-9. The gate and build keys are in Addendum 9 part 7 (f5ab8a8d6396).
- The synthesis flow defines nothing. `core/capstone_sublet_life.sv` sets `SL_FWD1` and `SL_SIM_KCHUNK 15` itself and
  undefines both after the module. `SL_EXP_L3_OFF` restores b42c8c644's CREVOKE path.

## What it changes

1. **L3, a one-pass CREVOKE.** Each chunk of 15 records is checked forward, then released prefix-first and spliced
   out.
   - A PARTIAL stop falls only at a chunk boundary, and the core turns it into an R-43 replay (HPM event 23).
   - The chunk is 15, not 16. Checking the record after a full chunk makes a chunk touch 16 page tags, which fit the
     record TLB's 16 entries; 17 thrash it. In sim, walks per record are 1.07 at K15 and 1.87 at K16.
2. **Sstc and the time CSR.**
   - stimecmp (0x14D), menvcfg.STCE and the time CSR are implemented in hardware.
   - STIP is the flop-to-flop compare mtime >= stimecmp.
   - mtime is wired from the CLINT through ariane to cva6 and is registered at every step.

## Divergences from the reference (capstone-qemu), accepted for this experiment only

- **Release order.** Records leave in list order, so the free list's order, and the ids handed out after a CREVOKE,
  differ from the reference's release from the end. Count and validity are unchanged.
- **The window between a stop and its restart.** A PARTIAL stop can leave live records under an already-released
  ancestor. The semantics owner's wording:

  > in the window between a PARTIAL stop and its restart, a CREVOKE of a fresh child of o can end records of o's run
  > that are not that child's descendants (they are ended by o's restart in any case)

  After the restart, every record derived from o is dead and every record outside o's subtree is unchanged, as in the
  reference. Sim arms b5b2-crevwin w0-w7 check this.
- **Detection per chunk.** L3 finds a not-live record, a cycle or the visit bound only when it reaches that chunk.
  Earlier chunks have already been released by then. A CREVOKE that ends with cause 29 can therefore leave part of the
  run released. In the corrupt-pointer arm x1-x3, 60 records were released before detection.
- **A corrupt stop record.** If the stop record's prev does not name the run's last member, the operation ends with 29
  (S_KF_W), possibly after earlier chunks were released. The reference repairs the stop's prev instead. This needs a
  corrupt table.
- **Sstc timing.** STIP follows a stimecmp write 2-3 cycles later (stimecmp_q, then stip_q, then mip_q), so a
  write-and-return can take one spurious S-timer interrupt. The privileged spec permits this.
- **Clearing STCE.** If STIP is 1 when M clears menvcfg.STCE, it stays pending until M writes mip.STIP.

## Limits a reader of this bitstream's results should know

- crevsv-kill and crevsv-none (sim) cannot fire their saved-position oracle under L3: sv_v_q is never set for KILL.
  Their passes on this RTL are not passes of that oracle.
- Under L3, the table checksum of a test whose S handler writes the table between a stop and its restart depends on
  the chunk size. In crevint-sh and crevsv-kill it differs between K15 and K16 (Addendum 9 part 7).
- time_i is unconnected in four tops that are not in the Xilinx flow: cva6_tb_wrapper, cva6_altera,
  ariane_verilog_wrap and ariane_gate_tb.

## Build and board record

**Synthesis-only gate (leffe, 2026-12-01 12:10Z): PASS on all three keys.** The readings and the sublet_life
census are in Addendum 9 part 8.

**Full build (leffe, launched 13:34Z, bitstream at 16:36Z, 3h02m, exit 0), graded against part 7's keys:**

| key | pre-registered | read | grade |
|---|---|---|---|
| placed LUT | 150,303 + 1,500 +- 3,000 = 151,803 +- 3,000 | 151,814 | PASS |
| placed FF | 68,506 + 1,300 +- 2,000 = 69,806 +- 2,000 | 69,851 | PASS |
| routing | 0 errors | 203,520 nets, 0 with errors | PASS |
| congestion | level <= 5 | placer max level 3; the router reported no effective-congestion block; Route 35-447 0 | PASS |
| loops | 0 | found_loop 0, Synth 8-326 0, routed check_timing 0, routed LUTLP-1 0 | PASS |
| WNS clk_out1 | b42c8c644's null band [-3.135, +4.345] | +2.261 ns, TNS 0 | PASS |

- The design-wide worst slack is +0.114, not on clk_out1. The MIG clocks freq_refclk and mem_refclk read +0.143
  and +0.177. There are 0 failing endpoints.
- BRAM 117 tiles, DSP 27, LUT as memory 2,916, slices 42,250 / 50,950.
- Synthesis: TM peak 5,249.8 MB, retiming 102/179/2475/266 (as the gate), guard peak 21.95 GB, largest process
  5.89 GB.

**Seal (named experiment, 2026-12-01 16:48Z):** `caplifive_ids55-native-tagcache-mlp-fpieee-hpmreplay-dynbypass3-dtlb64-shrinkfix-ic32k-r72-stcnoclaim-twc16k-merge-f2-hpmtag-lrscfix-tagoverlap6c-pagedtbl-r76-r75d-b5b2n-crev4b-wap-flu-r80-r77-crevx-sstc_eb0eed044.bit`, 11,443,722 B, sha256 3e1a57b06efd52cda16fbd28f0e26caa57d0faddf515c17519eae3c0ac5b07ba.
- The rtl lane copied it from the synthesis host and recomputed the sha256. It equals the host's hash and the
  tarball's inner `.bit` (synth-eb0eed044c26-exit0.tar.gz, sha256 cb472e9c…3b63, PROVENANCE HEAD eb0eed044c26).
- Mode 444 in the board's bitstream directory. The tarball and SEAL.txt are in `/mnt/hdd/<user>/synth/cxs-eb0eed044-full-out`.
- Authority: the runtime lane, 2026-12-01. The bitstream for a pre-registered measurement session is delegated;
  only a campaign seal needs the lead. Default and fallbacks are unchanged.

**Board record:** filled after the 5 Dec session (PREREG.md).
