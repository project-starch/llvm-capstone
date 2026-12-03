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
