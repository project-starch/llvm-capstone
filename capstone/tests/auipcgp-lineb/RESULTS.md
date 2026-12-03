# auipcgp on Line B: results (2026-12-03)

Pre-registration: PREREG.md, 3131e7a6b7bf, with Amendment 1 (c2e1e40efdd2; the control's count corrected at
2cacef313ae1), each pushed before the run it governs.

## The RTL directed test: the decode does what isa.md defines, in every arm

**Provenance.**
- Test: capstone-ariane compiler/auipcgp-directed 5206d5adb, `b5b2-auipcgp.S`.
- Decode: rtl's gap-auipcgp 25d01362b, on gap-batch = b42c8c644 + F1-A + F2 + b5b2-optab.
- Run by the rtl lane in comb-wt, rtl_commit 5206d5adb, dirty=no; memory delay 12; the debug-mint scaffold.
- ON: SUCCESS in 15,693 cycles (.sup/auid-on).
- OFF (+CAPSTONE_NO_AUIPCGP): SUCCESS, 2,059 traps (.sup/auid-off).
- **This lane re-read all 23 printed values** from the ON run's RVFI trace, each CAPPRINT's register as last written
  before it. They equal rtl's.

| arm | read | predicted | |
|---|---|---|---|
| (a) cursor, start, end differences (auipcgp + cincoffsetimm %pcrel_lo against lla + scc) | 0, 0, 0 | 0, 0, 0 | HELD |
| (a) the type field | 1 | 2 | MISSED (see below) |
| (a) ld through each | 0x5a5a, 0x5a5a | 0x5a5a, 0x5a5a | HELD |
| (b) auipcgp − auipc, imm20 0x80000, 0xfffff, 0x7ffff | 4, 4, 4 | 4, 4, 4 | HELD |
| (c) LINEAR gp: gp's cursor after, rd's type, rd − buf | 0, 0, 0 | 0, 1, 0 | type MISSED, the move HELD |
| (c) SEALED gp; UNINIT gp: traps, mcause | 1, 0x1a; 1, 0x1a | 1, 0x1a; 1, 0x1a | HELD |
| (d) cycles: back-to-back auipcgp, addi, scc gp (128 × 8, second pass) | 1,413 / 1,413 / 1,413 | auipcgp and scc within 1 % of addi | HELD |
| (e) traps across the out-of-window auipcgp, then across the ld | 0, 0 | 0, then 1 with 0x1c, or 0 if M checks no bounds | HELD on the "M checks no bounds" branch |
| trap count at the end | 2 | 3 (2 if M checks no bounds) | HELD on that branch |
| OFF control: traps | 2,059 | at least 2,056 | HELD |

**The two type misses are in the expected values, not the RTL.** LCC's type query returns `cap_type - 1`
(capstone_dyn_unit.anvil:403 at 25d01362b: "the spec numbers types with no NOT_CAP"), so NONLIN reads 1 and LINEAR
reads 0. The test's expectations used the RTL's internal enum, NONLIN 2 and LINEAR 1. The types read are the
definition's: NONLIN in (a), and LINEAR carried from gp in (c).

**What (d) shows.** auipcgp = scc = addi at 1,413 cycles for 1,024 ops, with gp NONLIN.
- On b42c8c644 alone, b5b2-optab reads the shared-rs1 scc at 3,079 cycles.
- So gap-batch's F1-A removes the rs1 claim on a NONLIN gp, for scc and for auipcgp alike.

**What (e) shows.** M mode on Line B checks no bounds on a plain load, as the pre-registered branch allowed. The
window check of a protected context is not exercised by this M-mode test.

## The twin instruction count

Pending: the boot is queued on the QEMU lock (PREREG, "The twin").

## What this does not show

- The decode on silicon, and its synthesis: rtl's batch, after lint, the sweep and the claim-auditor.
- Time.
