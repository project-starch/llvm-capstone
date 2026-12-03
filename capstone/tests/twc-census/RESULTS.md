# Lever 1, tag-write coalescing: the tag-write census of gcc train01 (results, 2026-12-03)

Pre-registration: PREREG.md, 7e33c7426ef8, with Amendment 1 (fddf6b0197b6) and Amendment 2 (b8dfb6104a0f), each
pushed before the boot.

**By the rule, neither verdict:**
- **The rule statistic:** 8 / mean(distinct tag words) over windows of 8 consecutive tag writes is **2.444**, between
  1.5 (dead) and 4 (worth a design).
- **Coalescable tag writes:** 59.9 % have an earlier tag write to the same word within the previous 7 stores, and
  70.9 % within 31.
- **The model against silicon** matches tag writes within 1.4 % and tag reads within 0.6 % per 1,000 instructions. Its
  pre-registered band for ev25 misses by 9.6×, because the model compares every load where silicon sees only D$
  misses (below).

## The boot

- **What ran:** census QEMU 2bcd21e3e833f3f0 (capstone-qemu compiler/twc-census 029ed37039), plugin 0f09ecfb16dbc148,
  initramfs 3c918798f1f2adca, trapk-749fed26, fw-y, -m 963M. All as registered.
- **Timing:** it waited 2,849 s for the QEMU lock and ran 772 s. QEMU exited rc 0.
- **The window:** gcc train01's mark1/mark2, 13,356,552,215 instructions, any privilege. Silicon's TAGF-gtr bracket is
  13.58 G.

## Controls (all hold)

| check | census | executed | difference |
|---|---:|---:|---:|
| U-mode TCG loads | 1,198,695,142 | 1,198,698,674 | −0.0003 % |
| U-mode TCG stores | 421,344,752 | 421,366,777 | −0.0052 % |
| U-mode capability loads (hook) | 1,716,632,242 | 1,716,632,415 (LDC) | −0.0000 % |
| U-mode capability stores (hook) | 1,206,952,336 | 1,206,991,969 (STC) | −0.0033 % |

- **Every difference is below the 0.1 % bar.** All are short, as a faulting store, which executes twice and writes
  once, makes them.
- **The other checks:** no accesses out of scope, none without a hwaddr, and 188,253 I/O accesses. gcc's .s is the
  reference, c786c07f51d56232.
- **Planted controls:** ctl.c 20/20; the reader's planted capture is read back exactly; a missing SNAP or pgfree line
  is an ERROR.

## The model's tag operations (all privileges, in scope)

- **Stores:** 1,873,604,285 in scope, of which 1,772,459,525 (94.6 %) are on marked pages.
- **Page fills:** 47,440.
- **Tag writes (TAG_WR): 352,783,720.** U 333.6 M, S 14.0 M, M 5.2 M.
- **Freed by the tag-word cache:** 1,419,723,245. That is 80.1 % of marked-page stores.
- **Loads:** 2,937,574,369 on marked pages; 55,565,876 cache fills; 7,807 boundary invalidations.
- **The store mix:** STC dominates U-mode stores, 1.21 G against 0.42 G integer and FP stores. LDC dominates loads,
  1.72 G against 1.20 G.

## The model against silicon (Amendment 2's mapping; reported, not bars)

| per 1,000 instructions | model | silicon TAGF-gtr | ratio | band | |
|---|---:|---:|---:|---|---|
| ev24 tag reads: cache fills | 4.160 | 4.137 | 1.006 | ±25 % | IN |
| ev26 tag writes: TAG_WR | 26.413 | 26.782 | 0.986 | 1.0-1.6× | MISSED by 0.014, low |
| ev25 marked-page loads freed | 215.775 | 22.454 | 9.61 | ±25 % | MISSED |
| ev27 page fills | 0.0036 | (not read) | | | |
| ev6-like: TCG stores, any privilege, no AMOs | 48.409 | 47.127 | 1.027 | (none) | |

**By Amendment 1's text the verdict is therefore marked "model not matched to silicon".** What each miss is:
- **ev25 is a mapping error, not a model error.**
  - The tag FSM sits in the D$'s AXI adapter. A write-through D$ sends every store there, but a load only on a miss.
  - ev25 therefore counts marked-page D$ REFILLS that the cache frees, while the model compares every load.
  - Confirmed by the rtl lane (2026-12-03): a load reaches wt_axi_adapter only from the D$ miss unit
    (wt_dcache_missunit.sv:497, a cacheable refill, and :522, the non-cacheable path). A D$ hit never consults the
    TWC. So ev25 counts marked-page refills the TWC freed, and ev24 those it did not (wt_axi_adapter.sv:511-513).
  - A faithful load side would consult the model TWC only on modelled L1D misses: 32 KiB, 8 ways, 16-byte lines,
    pseudo-random replacement, write-through, no write-allocate. That is not run here.
  - It does not touch the stores: every store goes out on a write-through D$, so the store-side mapping stands (the
    rtl lane). The model's cache state differs from silicon's only where a word leaves the cache while its line stays
    in the D$.
  - The fill count, which is what installs entries, agrees with ev24 to 0.6 %.
- **TAG_WR reads 1.4 % below ev26.**
  - Amendment 2 expected at or above, because ev26 counts write requests after the write buffer merges stores.
  - The 1.4 % is smaller than the twin-to-silicon difference in the store rate itself: ev6-like reads +2.7 %.
  - So the merge is small, if it exists, and the model's tag-write rate matches silicon's.

## Coalescing

**The TAG_WR stream** (352.8 M members):

| | N = 8 | N = 32 |
|---|---:|---:|
| mean distinct tag words | 3.273 | 8.256 |
| **N / mean(distinct)** (the rule's statistic at N = 8) | **2.444** | 3.876 |
| mean(N / distinct) | 2.924 | 4.788 |
| TAG_WRs with an earlier TAG_WR to the same word within the previous N−1 stores | 59.94 % | 70.87 % |

- **N = 8 distinct-word histogram** (share of windows): 1: 3.9 %, 2: 30.1 %, 3: 26.9 %, 4: 21.9 %, 5: 11.1 %, 6: 4.1 %,
  7: 1.6 %, 8: 0.5 %.
- **Runs** of consecutive TAG_WRs to one word: 141.4 M, mean length 2.49.
  - 46.0 % have length 1, 20.6 % length 2, 11.7 % length 3, 7.7 % length 4.
  - 5.5 % have length 8, a peak. It is not attributed here.

**The U-mode store stream (v1's upper bound):** 1.628 G members; N = 8: 8 / mean(distinct) 2.923; N = 32: 5.020.

## Predictions graded

1. **8 / mean(distinct) on the TAG_WR stream at N = 8 lies in [1.5, 3.0], neither verdict: HOLDS** (2.444).
2. **It lies at or below the U-store stream's: HOLDS** (2.444 against 2.923).
3. **The model reproduces silicon within the bands: MISSED** on ev25 and narrowly on ev26 (above). ev24 holds.

## For splitting silicon's ev28 (Amendment 2's counters)

- **CPTAG executed:** 64,803 queries and 91,894 acknowledges, 0 other immediates. That is 0.0049 and 0.0069 per 1,000
  instructions.
- **pgfree** across the window is 64,653, within 150 of the query count. That is consistent with one query per freed
  page, as the runtime lane read captag.c.
- **Page fills:** 47,440, 0.0036 per 1,000.

What these walks and fills cost in ev28's cycles is the rtl lane's split.

## What it decides

**By the runtime lane's rule:** neither "dead" nor "worth a design".

**The scale, outside the rule:**
- About 60 % of gcc's tag writes repeat a tag word written within the previous 7 stores. If those all merged, tag writes
  would fall by up to 60 %, but only where coalescing can hold a write that long.
- Whether the exposed tag-write cost falls in proportion depends on queueing, which this census cannot see.
- The decision is the runtime and rtl lanes'.

**Formula note** (the rtl lane, 2026-12-03):
- The adapter forms the tag byte as CAP_TAG_MEM_BASE + ((paddr − 0x8000_0000) >> 4), wt_axi_adapter.sv:295-296.
  The plugin uses CAP_TAG_MEM_BASE + (paddr >> 4), following ariane_pkg.sv:664's inexact comment.
- The two differ by 2^27, which leaves word identity, the 5-granule offset and the cache index (tag-byte address bits
  [16:3]) unchanged. No reading changes.

## What this does not show

- Time, or queueing.
- The D$: the model consults the tag-word cache on every load, while silicon does so on refills only (above).
- Write-buffer timing: windows are counted in stores.
- Any stage other than gcc train01.
