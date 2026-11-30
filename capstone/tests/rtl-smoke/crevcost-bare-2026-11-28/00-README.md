# crevcost-bare-2026-11-28

The cost of CREVOKE on Line B's final core b42c8c644, for the paper's revocation-latency rows (item 2.6 of
docs/plans/2026-11-28-line-b-completion.md). It also carries two fold-ins: CSMINT on the final seal, and R-80's fixed arm
read on b42c8c644 itself (ISSUES S-35's owed reading). Bare JTAG images; no image holds a custom-3 encoding.

**Siblings:**
- `crevoke4b-bare-2026-11-25`: the interruptible CREVOKE's correctness kit. Its `inc/` and its `sublet-life` control are
  used here byte-identical (control sha256 ecbfe9171c0dbbbf).
- `csmint-bare-2026-11-23`: CSMINT on d0afdb40f. Its images record nothing on b42c8c644 (custom-3 recorder), so
  csmint-vm, csmint-vm-nc and csmint-pmp are rebuilt here from b42c8c644's sources. csmint.S is a legacy scaffold at
  b42c8c644 and is not built.
- `b5b2-ldcfix-bare-2026-11-25`: R-80's fix kit. Its b5b2-ldcexc2 image is used unchanged, from its own images/.

**The test** is `tests/b5b2-crevcost.S` (capstone-ariane b5b2-crevcost 9c8cff3c2, byte-identical; the design is in its header):
- an M-built paged table at 0x81000000, fully written;
- a run of N + 1 records, contiguous or scattered over record pages, with consecutive records P >= 32 pages apart in
  the free list, so they miss the 16-entry record TLB;
- CREVOKE timed in mcycle with HPM 29 / 31 / 23 / 2 across the site, without and with a 100 Hz M timer.

**What silicon can and cannot show:**
- **Graded:** the answers, the ids by the free-list formula, the checksum's independence of where an execution stopped,
  and the walks and accesses per node.
- **Recorded:** the cycles, the restarts and the handler's cost. Those are the cost rows.
- The chunk path (resumed or rescanned) is read only in simulation.

`build.sh` builds the images and `images/SHA256SUMS` pins them. `PREREG.md` holds the boot order, the predictions and
the void rules. `expected-vectors.json` holds the exact vectors of the control and fold-ins. `crevcost-grade.py` grades
a session from the raw captures; `crevcost-grade-selftest.py` and its output show that it passes a good session, misses
on each perturbation, and reads NO DATA on an empty one.
