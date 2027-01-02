# Full vs Plain user-instruction gap: codegen and allocator hunts closed (2027-01-02)

**If anyone reopens the allocator, start here:** Full's free runs 19 structural instructions (the page-index lookup that
recovers the allocator's own pointer), 12 codegen ones, 10 protection checks and 1 CREVOKE more than Plain's.

Arms: L5-A (Full: L4-A + `+cap-crvc`, libc L4, runtime WF) against PLMULA (Plain, matched compiler, unlocked musl). User
mode only, QEMU per-address censuses (mixpc/mixphase plugins), each payload's own kernel Image. Counts are mapped to each
program's ELF by instruction word; Full maps with no word mismatches, Plain's rows from other programs are dropped by
word. Both runs produced the reference outputs. Closed by the runtime lane with the numbers below; do not reopen
without new data, e.g. a different compiler, libc or core.

## gcc train01 (whole run)

Full 11,803,380,633, Plain 10,840,933,624, gap +962.4 M (+8.88 %): application +806.0 M (83.7 %), libc and runtime
+156.5 M (allocator +160.0 M).
Families, share of Full: bounds 1.99 %, moves 1.40 %, allocator 1.36 %, other add/cincoffset 0.94 %, stack 0.67 %,
other memory 0.54 %, globals 0.51 %, control 0.50 %.

Upper bounds of what codegen could remove, without changing any protection:
| candidate | instructions | share |
|---|---:|---:|
| pointer-to-integer copies (`mv` of a capability whose only consumer is an integer op) | 63.5 M | 0.54 % |
| allocator frames and call layers (lifetime ops themselves: 2.0 M) | 51.9 M | 0.44 % |
| null capabilities through x0 | 16.2 M | 0.14 % |
| the same global derived again in one invocation (before register-pressure costs) | 16.1 M | 0.14 % |
| bounds repeated within a call / loop-invariant bounds | 20.2 M / 10.6 M | 0.17 / 0.09 % |
| joint, first four rows | 147.7 M | 1.25 % (≤ 0.63 % of time at half) |

Not removable by codegen alone: copies before `shrink`, which narrows its own register (32.4 M, 0.27 %); it needs a
non-destructive form (an instruction). Closed: the joint bound is under the 0.7 %-of-time line set for a build.

## perl full test (test.pl window)

Full 77,259,795,758, Plain 71,998,600,449, gap +5.26 G. The libc allocator: Full 8.77 G, Plain 6.29 G,
+2.48 G = 47.2 % of the gap, 3.21 % of Full.

Per call, after L4: free about 190 vs 126 instructions (18.2 M calls, +1.20 G); malloc + calloc + realloc about 260 vs 199
(20.4 M app calls, +1.28 G). Per entry: `__libc_malloc_impl` 79.9 vs 64.2, `enframe` 68.7 vs 65.6, `alloc_slot`
112.7 vs 103.6, `__libc_realloc` 220.6 vs 124.3 (not annotated: it inlines the same lookup and saves 12 callee
registers against Plain's 7).

Free's always-taken path, 156 instructions against Plain's 99 (frames equal):
- `heap_access` (35): protection checks 8 (liveness probe, Sv39 range, base, three index-level null tests); structural
  lookup 19 (derive and bound `__malloc_page_root`, three index levels, derive the allocator pointer); codegen copies 3;
  the tail jump 1.
- `free_slot` over Plain's inlined body, +22: CREVOKE 1 and its issued-pointer test 1; 4 that need a capability
  subtract or align-down (`neg` + `cincoffset` for Plain's `sub`, `and` + `neg` + `cincoffset` for Plain's `and`);
  8 codegen (size-class table address formed twice, two header reloads, a capability-to-integer copy, an extra load).
malloc's path, 62 against 53: issue 1 and its test 1; `n ? n : 1` 2; bounded global derivation about 4 (protection);
codegen 1.

"Neither" (not a lifetime operation, not a protection check), as a share of perl's user instructions:
| part | instructions | share |
|---|---:|---:|
| codegen (free 12 per call, malloc about 2) | 247 M | 0.32 % |
| needs an instruction (capability subtract / align-down) | 73 M | 0.09 % |
| structural lookup (a page-to-parent cache could skip it) | 346 M | 0.45 % |
| all "neither" | 593 M | 0.77 % |

Closed on cost and risk, not on the 0.5 % rule (the whole of "neither" exceeds it): the largest part, a lookup cache,
would sit in front of free's liveness and base checks and needs invalidation that is right in every case, where an
error is a temporal-safety hole, for at most about 0.4 % of one stage's time. The codegen part alone is 0.32 %.

## LTO and IPRA on both arms (closed the same day)

Full L4AL and Plain PLMULA, each arm's measured compile and link lines replayed with `-flto` alone (full LTO, O2 at the link,
every profile and arm option handed to the LTO code generator; the application only, the C libraries stay ordinary
archives on both arms). Twin censuses of each arm's own payload image, with every output check passing:

| stage | Full instructions | Plain instructions | Full/Plain |
|---|---:|---:|---:|
| gcc train01 | −5.29 % | −5.54 % | 1.0904 → 1.0934 (+0.27 %) |
| perl makerand | +2.26 % | +1.44 % | 1.0338 → 1.0422 (+0.81 %) |
| perl test.pl | −3.45 % | −4.19 % | 1.0731 → 1.0814 (+0.78 %) |

LTO helps Plain more than Full on every stage, so Full/Plain gets worse; closed under the runtime lane's kill gate (an
improvement under 0.5 % on both stages). IPRA cannot be tried: `-enable-ipra` trips an assertion in the Capstone assembly
printer on the synthesized `__capstone_cap_init` in any module with an address-initialized pointer global, with or without
LTO (not root-caused). PGO was excluded up front: the gcc stage is a train input.
