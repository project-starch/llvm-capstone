# Write-first heap index and group header: QEMU results (2027-01-02)

Change, asked by the runtime lane: on a fresh page, one fault instead of two (a read that maps
the zero page, then a copy-on-write fault at the first store), with no check removed.
- `malloc-mapping.c` mr_record: one volatile byte store to the home slot's tail padding (static-asserted outside the
  owner granule) before the open-addressing probe reads `mr_live`. Every slot is still checked.
- musl patch 0016 (after dev's 0015, calloc/unlock): a compiler barrier between alloc_group's `m->mem->meta = m` and the active_idx bitfield write, so
  the header's first access is a store.

Why: a faulttrace of the Full arm's perl full test (measured LPF payload) attributed 147,591 anonymous read faults by
faulting pc, per process (317 perl processes): alloc_slot 60,705 (the bitfield load, link 0x1acc40), __heap_mapping
39,800 (mr_record's probe, 0x12424), calloc 36,646 (musl's allzerop, left alone), Perl_Slab_Alloc 9,024. Each
alloc_slot/__heap_mapping read was followed by a zero-page COW of the same page.

Controls (before the change): the unchanged musl tree copy and worktree reproduce sdk-lp64d's libc
(d3276334130acccf) and runtime archives (cc3cfaf0c73c0970, b8cac315c393a7c8) byte for byte; perl relinked through
the same SDK path reproduces the measured perl (ba409ffa4881319e). After it, only malloc.o and
libapplication-runtime.a change; the generated code shows the meta store ahead of the bitfield load and the padding
store ahead of the probe's first load.

Effect, perl full test (Full, faulttrace, test.pl window, perl processes), same footing, only the two archives differ:

| | control (ba409ffa) | write-first (ed60c2d0) |
|---|---:|---:|
| faults | 597,928 | 499,772 |
| anon-new rw read | 147,591 | 49,480 |
| wp-copy of the zero page | 138,699 | 40,588 |
| anon-new rw write | 244,062 | 342,173 |

Outputs: makerand.out 539d02dc10fabf70 and test.out d9e88cdc9c12ac02 in both runs.

Gates (one twin boot, predictions written first; mapping-reuse-probe.c, + the new mode reindex), variants on-ctl
(unchanged), on, off (reuse OFF), nozero (TEST_NO_ZERO), live64 (TEST_LIVE=64):
- on-ctl and on: identical counters in all nine modes (control hits 147 puts 147; reuse OK hit=1; saturate 320/480/0;
  realloc 1/3/evicted 1; pressure puts 60 evicted 60; stale200, stale16, alias: fault cause=25).
- off: hits 0 throughout; reuse OK hit=0. live64: saturate 128/192/288, reuse OK.
- nozero: reuse `UAF-FAIL reuse data of the previous block is visible` (the mutant fires). Its control and stale
  modes fault with cause 24; the same mutant built from the UNCHANGED sources does the same, twice each, so that is the
  mutant's, not the change's.
- reindex (new: free and reallocate a 200 KB block 64 times, so the owner check runs on index pages that are no longer
  fresh): `UAF-REINDEX-OK same_address=63 of 63` on every variant, hits 63 with reuse, 0 without.
Not addressed: the page-index leaf check (~5 faults per process) and calloc's allzerop reads.
Policy check: check-mallocng-policy.py now lists 0016 as reviewed (after 0015). Against musl-1.2.5.tar.gz (sha256 pinned): the
patched tree passes (20 PASS); the same tree without the listing fails on malloc.c; the tree before 0016 with the listing fails
on malloc.c; try_avail and alloc_slot still equal upstream token for token.
On dev's series (0015 = calloc/unlock): 0016 applies with fuzz 0 to the L3 musl tree (0015 applied), and dev's
check-mallocng-policy.py with 0016 listed passes that tree (0 FAIL) and fails it without 0016. The measurements above
were taken on the 0014 series (a37ed94c5a89); the two patches touch disjoint functions.

Gates re-run on dev's tree (f357e5324187, 2027-01-02). dev does not carry the lp64d switch (compiler/lp64d-virtual; dev's
runtime cmake has no lp64d assembly rule), so this boot ran on dev's default virtual ABI, lp64: musl prepared by dev's
prepare-musl-capstone.sh (series through 0015; + 0016), libc built lp64 with llvm-c9 (only malloc.o differs between the two),
runtimes from dev (on-ctl) and from this branch (on, off, nozero, live64), probes linked lp64. All 45 rows (5 variants x 9 modes)
are identical to the 0014-series boot above, including on-ctl = on in every mode, the nozero mutant's reuse failure and
control-mode fault, live64's saturation counts, and reindex 63 of 63.
