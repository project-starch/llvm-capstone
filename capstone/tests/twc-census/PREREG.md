# Lever 1, tag-write coalescing: the tag-word census of gcc train01's U-mode stores on the twin (pre-registration, 2026-12-03)

Written by the compiler lane before the boot, at the runtime lane's request (2026-12-03).

**Where the question comes from:**
- **rtl's simulation** (capstone-ariane tag-expose e4b7991cc): a tag write costs the core about its queue wait when
  the store path is contended.
- **Silicon gcc train01 is contended:** ev28 reads 4.1 G over 0.42 G tag operations (b5b2-tagpath TAGF-gtr), about
  9.8 cycles per operation.
- **The inferred exposed cost** is about 7.5 % of gcc's cycles.

Coalescing can remove only tag writes that share a tag word inside a burst. This census asks how often gcc's stores
do.

## The instrument

**QEMU:** capstone-qemu compiler/twc-census e568339c6a, binary 8d3344c219c99d4c. It is qemu-crv's source
(3a9fc391678e) plus three measurement-only changes:
- **The capability-store hook:** the 16-byte capability stores (STC and CSTRAW) write RAM through a host pointer that no
  plugin memory callback sees. Each one calls the plugin through $CAPSTONE_TWC_HOOK with its physical address and
  privilege.
- **The privilege:** realize publishes &env->priv in $CAPSTONE_TWC_PRIV, because the 8.1 plugin API gives no privilege.
- **The nested lane's cputlb fix** (c3f93ba340): without it, a plugin with memory callbacks never boots a kernel.

**Plugin:** twcensus.c (this folder; .c ab4efa8f35fe231e, .so 57dcb96da03eb420).
- **The stream:** every U-mode (priv 0) data store to RAM, in execution order. TCG stores come from the write memory
  callbacks, and capability stores from the hook.
- **Tag word** = physical address >> 7: one 64-bit tag word covers 8 granules of 16 B. A store is counted at its first
  byte.
- **Windows:** sliding windows of N = 8 (the write-buffer depth) and N = 32 consecutive stores. Each window records how
  many distinct tag words it touches.
- **Runs:** a histogram of run lengths, where a run is consecutive stores to one tag word; runs of 64 or more share the
  last bin.
- **The gcc window:** SNAP at gcc's mark1/mark2.

**The stream is ALL U-mode stores, not only stores to tag-marked pages.**
- That is the first cut the runtime lane accepted. This twin does not model which pages the silicon tags.
- **TWC's free rule is not modelled,** so this is an upper bound on what coalescing could take. Silicon reads 43 % of
  gcc's tag writes freed.
- **Windows are counted in stores, not cycles:** a window of 8 stores is not a burst on silicon.

**The image:** B5TL1's gcc on train01 alone, the gcc train kit's CF stage (native f800e015d161c911). Built by
make.sh (c4/twc, 0360877e0c010f10) on the board's base rootfs, with lbcount's init and capmix3's mark1/mark2.
initramfs 3a98c2538d6d1687.

**The boot:** drive.py (c4/twc, 6bbd61f30fb23146).
- qemu-twc with `-cpu rv64,sstc=false,x-capstone-trap-route=true,x-capstone-supervisor-refs=true,x-capstone-raw-moves=true`;
- trapk-749fed26's Image, fw-y, -m 963M;
- the plugin `out=census.txt`;
- under the QEMU lock, with a bound of 21,600 s.

**The reader:** twcread.py (this folder, 04819f708eb2859f) reads SNAP 2 minus SNAP 1.
- A SNAP count other than two, a missing histogram or a missing gcc .s hash is an ERROR.
- It reports N/mean(distinct), mean(N/distinct), the distinct histograms and the run histogram.

## Controls

1. **The census logic on planted streams:** ctl.c, with its output in ctl.out. Every planted value is read back.
   - one word ×100: h8[1] = 93, h32[1] = 69;
   - two alternating words: h8[2] = 93, run[1] = 99;
   - 32 cycling words: h8[8] = 93, h32[32] = 69;
   - sequential 8-byte stores: runs of 16, h8 90/63, h32 9/120;
   - a run of 100: the ≥ 64 bin.
   (Case D's first hand-written expectation was wrong, 81/72; the values follow from the window positions and the
   program reads them.)
2. **The reader on a synthetic capture:** planted means 2.000, 5.333 and 6.000 are read exactly. A one-SNAP capture is
   an ERROR (rc 1).
3. **In the boot, each a check on the instrument and printed by the reader:**
   - The hook's U-mode capability writes equal the executed U-mode STC + CSTRAW count. A difference beyond 0.1 % voids
     the census.
   - The TCG U-mode writes lie at or below executed store + AMO + SC, and at most 0.1 % below store + AMO. A store
     that page-faults executes twice and writes once.
   - gcc's .s equals the reference, c786c07f51d56232. Otherwise the boot is VOID.

## The rule (the runtime lane's)

On the primary statistic, **stores per distinct tag word in N = 8 windows = 8 / mean(distinct)**:
- **≤ 1.5: lever 1 is dead.** Coalescing removes at most a third of the writes, before the free rule.
- **≥ 4: worth a design.**
- **Between the two:** neither verdict. The number goes to the runtime and rtl lanes, with the run histogram and the
  N = 32 figure.

mean(8/distinct) is reported beside it and is not the rule's statistic.

## Prediction

**8 / mean(distinct) at N = 8 lies in [2.0, 3.5]: neither verdict.**
- gcc's stores include prologue saves and struct stores in runs to one frame or object, which shares words.
- Its pointer-chasing writes into IR nodes and hash tables scatter.
- The N = 32 figure is at least the N = 8 one, up to edge effects: a 32-store window is four 8-store windows, whose
  distinct words it can only merge.

## What this does not show

- Time, and which stores the silicon tags.
- TWC's free rule.
- Any stage other than gcc train01.
- Kernel and firmware stores, which the census excludes.

## Amendment 1 (2026-12-03 14:30Z, before any boot): the census models the silicon's tag writes (v2)

The v1 boot never ran. It was stopped while waiting for the QEMU lock, after the rtl lane gave the silicon's rule
(capstone-ariane b42c8c644 wt_axi_adapter.sv, unchanged in the gap batch). The runtime lane added the clear side:
the trap kernel's arch_free_page acknowledges each freed page with CPTAG. v2 counts the tag writes that rule makes,
not every U-mode store. The v1 statistics stay as a second stream, the upper bound.

**The rule, as modelled** (twcensus.c v2, header comment):
- **Scope:** D$ loads and stores with a physical address in [0x8000_0000, 0xBC2D_2D2D), any privilege. AMOs and LR/SC
  are out of scope.
- **Page mark:** QEMU's may_hold_tags, read live. It is set by the first tagged store to the page, and cleared by a
  CPTAG acknowledge that finds the page empty. That first tagged store pays TAG_FILL and its own TAG_WR.
- **Unmarked pages:** a store pays nothing, and a load skips the tag read.
- **Marked pages:** a store pays one TAG_WR, unless the TWC holds its tag word with the same byte for its granule.
  That byte is 0 for a plain store, and the stored tag for an STC or CSTRAW.
- **The TWC:** direct-mapped, 2^14 entries, indexed by tag-word address bits [16:3].
  - A tag byte's address is 0xBC2D_2D2D + (paddr >> 4), and a tag word is the 8-byte word holding it. Words are
    therefore offset 5 granules from 128 B data boundaries.
  - It is filled by marked-page loads that miss, with the word's current 8 tag bytes from QEMU's tag map.
  - A TAG_WR on a hit rewrites that byte (merge). A TAG_WR on a miss installs nothing.
  - TAG_FILL invalidates the page's two boundary words.

**The instrument, replacing v1's:**
- **QEMU:** capstone-qemu compiler/twc-census 029ed37039, binary 2bcd21e3e833f3f0.
  - The hook now also covers LDC and CLDRAW, and carries the tag a capability store writes.
  - realize publishes the page-mark and granule-tag queries.
- **Plugin:** twcensus.c v2, 9899c4ea7aca1ab8 (.so b8b76f9fad0e5855).
- **Reader:** twcread.py v2, f6893bf74c4d3460.
- **Unchanged:** the image (initramfs 3a98c2538d6d1687), make.sh and drive.py. drive.py loads the same paths.
- The v1 files are at 7e33c7426ef8.

**Controls, run before this amendment:**
1. **ctl.c v2** (3f6a2ab1d74e2978, output ctl.out) runs the model on planted accesses with stubbed queries. All 20
   checks pass:
   - the tag-word offset;
   - unmarked pages pay nothing;
   - the first tagged store pays TAG_FILL + TAG_WR;
   - a store miss installs nothing;
   - a load fills, freeing a matching store;
   - merge, then free;
   - coalescing at 6 and 11 stores apart;
   - TAG_FILL invalidating a shared boundary word.
2. **ctlread.c** (c01db26dc5d75de0) feeds the plugin's own SNAP output around a planted run to twcread.py. It reads
   back 40 TAG_WRs, runs of 4, 30 coalescable, and 27.27 % of N = 8 windows at 2 distinct. A one-SNAP capture is an
   ERROR (rc 1).
3. **In the boot,** each printed by the reader:
   - U-mode TCG loads and stores against executed loads and stores. They may fall short by faulting
     re-executions, at most 0.1 % below.
   - Hook capability loads and stores against executed LDC + CLDRAW and STC + CSTRAW, within 0.1 %.
   - gcc's .s equals c786c07f51d56232.
   - Any of these failing voids the census.

**The model against silicon (b5b2-tagpath TAGF-gtr: 0.42 G tag operations on gcc train01, 43 % freed):** reported
beside the result, and not a bar. It assumes "tag operations" means marked-page stores, TAG_WR + freed.
- If the model's marked-page stores are within ±25 % of 0.42 G and its freed share within ±10 points of 43 %, the
  model reproduces silicon.
- Otherwise the verdict below is marked "model not matched to silicon", and the runtime lane's definitions of the
  silicon counters decide the mapping.

**The rule, on the TAG_WR stream** (the runtime lane's statistic, applied to the faithful stream):
- 8 / mean(distinct tag words) over sliding windows of 8 consecutive TAG_WRs: ≤ 1.5 dead, ≥ 4 worth a design, neither
  between.
- Reported beside it, not the rule: the share of TAG_WRs with an earlier TAG_WR to the same word within the previous 7
  in-scope stores (a write buffer of 8 stores), and within 31. The N = 32 figures. The U-mode store stream, v1's.

**Prediction:**
- 8 / mean(distinct) on the TAG_WR stream lies in [1.5, 3.0]: neither verdict. It sits at or below the U-store stream's,
  because the TWC frees exactly the repeats that follow a load.
- The model reproduces silicon within the bands above.

## Amendment 2 (2026-12-03 14:40Z, before any boot): counters to split silicon's ev28, and per-1,000-instruction rates

At the runtime lane's request, the v2 boot was stopped while waiting for the QEMU lock. The rtl lane's event
definitions (b42c8c644 wt_axi_adapter.sv:505-515) show that ev28, the tag FSM's busy cycles, also carries page fills
and the trap kernel's CPTAG walks. Those walks read up to 33 tag words per query or acknowledge, and arch_free_page
issues one per freed page. Added, all over the gcc bracket:
- **Every executed instruction,** any privilege, counted per translation block. That gives per-1,000-instruction
  rates beside silicon's.
- **Executed CPTAG,** any privilege (custom-0 0x0b funct3 6), split into query (imm 0) and acknowledge (imm 1).
- **pgfree from /proc/vmstat,** printed by the stage script right before mark1 and right after mark2, as a check on
  the CPTAG count.
- **Page fills** were already counted, as tagfill.

**The model against silicon, re-mapped** to the rtl lane's definitions in place of Amendment 1's assumption. Per 1,000
instructions:
- TWC fills against ev24 (tag reads: marked-page loads that missed);
- marked-page loads freed against ev25 (loads only);
- TAG_WR against ev26 (tag writes);
- tagfill against ev27.
ev26 counts D$ write requests after the write buffer merges stores, while the model counts store instructions, so the
model's TAG_WR can only read at or above ev26 for the same stream. The bands for "reproduces silicon": ev24 and ev25
within ±25 %, and TAG_WR between 1.0× and 1.6× ev26. These are reported beside the result, not bars.

**Files:**
- twcensus.c 7946b0703565a969 (.so 0f09ecfb16dbc148);
- twcread.py ff3e877124c2a38c;
- ctlread.c bd093fc6d9aad68a, whose planted 40 TAG_WR in 10,000 instructions reads 4.000 per 1,000;
- make.sh 714b5aae84abec6d, image initramfs 3c918798f1f2adca;
- ctl.c is unchanged, still 20/20.

The QEMU, the rule and its prediction are unchanged.
