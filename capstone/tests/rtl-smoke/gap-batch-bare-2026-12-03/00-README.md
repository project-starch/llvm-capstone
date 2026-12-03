# gap-batch-bare-2026-12-03

This kit reads the gap batch's three RTL changes on silicon:
- F1-A: a FLU op that hands rs1 back unchanged no longer claims rs1.
- F2: an LDC pops at its tag, like a plain load.
- auipcgp: the custom-1 decode `auipcgp rd, imm20` = `scc rd, x3, pc + (imm20 << 12)`.

It runs on either gap-batch seal: Full is capstone-ariane gap-batch 8cce17865, +Spatial is gap-batch-spatial 56a2b305f. The record and the synthesis keys are in llvm-capstone capstone/docs/plans/2026-12-03-gap-batch.md.

**Siblings:**
- `b5b2-ldcfix-bare-2026-11-25` is the source of the wrapper (`inc/`, byte-identical, b5b2n's) and of the control.
- `sublet-life`'s image is byte-identical to theirs.

**Images, in this order:**
- `sublet-life`: the control. Its vector also tells a Full seal from a +Spatial one, in 14 positions.
- `b5b2-f1hazard`: 15 values a younger instruction reads from a kept rs1 (arms P0, A1-A6, A11-A14).
- `b5b2-f2ldc`: 9 values around back-to-back LDCs, LDC/plain-load and LDC/store overlaps, and LDC -> FLU -> STC -> LDC.
- `b5b2-auipcgp-smoke`: the decode's pc-relative cursor, its use as a load base, the scc twin, and the sign extension of imm20.

**The tests** are capstone-ariane gap-kit fd8b41648's `verif/tests/custom/capstone/` files, unchanged:
- gap-kit = gap-batch 8cce17865 plus a `CAP_MINT_CSMINT` path for the capability over buf;
- on the simulation path the code assembles byte-identical;
- the arms that need the debug CAPTYPE (f1hazard A7-A10, auipcgp S5) are simulation-only.

No image holds a custom-3 encoding (checked by build.sh). `PREREG.md` holds the vectors and the grading. `expected-vectors-<tree>.json` carries the same for graders.
