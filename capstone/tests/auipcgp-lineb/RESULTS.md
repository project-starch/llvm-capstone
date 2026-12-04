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

**The boot.**
- QEMU 8fff52dad8e05ed8 (c4/qemu-crv-agp) with `x-capstone-auipcgp=true`, trapk-749fed26, fw-y, -m 963M, capmix3 at
  shift 4. The initramfs is c8f99abfcfbb2a67, as registered.
- It waited 10,755 s for the QEMU lock and ran 6,543 s. QEMU exited rc 0; every stage rc 0; no cut.

**The reader, agpcount.py, was repaired after pre-registration and before the boot.**
- Its registered hash was 389009c1d8ca0a3c. It had libcount.py's malformed header: building it from lbcount2.py dropped
  the shebang's first three characters (libc-flags RESULTS, "The boot").
- It ran as 66f82e97804465dc. Its diff against the repaired libcount.py (a0eef542e1575dc2) is the header comment and the
  arm names, B5TL1DV and B5TL1DVG in place of B5TL1 and B5TL1LC. No other line differs.

### Predictions graded

1. **Reader control: HOLDS.** B5TL1DV-538.imagick_r reads 94,485,956 image instructions, against 94,485,868 ± 3,000
   (+88).
2. **Outputs equal between the arms: HOLDS.**
   - Each stage's @@SPEC-HASH set, tick lines removed, is equal between DV and DVG: perlbench 560 lines, gcc 5, mcf 5,
     lbm 4, imagick 8, nab 5, xz 26.
   - gcc's .s is c786c07f51d56232; makerand.out 539d02dc10fabf70; test.out 9d69bc61ad526a1e; imagick's
     test_output.tga 3f70992184b213de.
3. **Instructions removed, DVG against DV:** gcc, xz, nab, imagick, mcf and lbm HELD. **perlbench makerand MISSED, high.**
   None is added on any stage.

| stage | B5TL1DV | B5TL1DVG | delta | band | |
|---|---:|---:|---:|---|---|
| gcc train01 (image) | 12,228,672,855 | 12,063,034,821 | −165,638,034 (−1.355 %) | 0.95-1.8 % | HELD |
| perlbench makerand (image) | 3,094,620,533 | 2,862,671,594 | −231,948,939 (−7.495 %) | 1.5-2.8 % | MISSED, high |
| perl test.pl, harness window (whole-user; not a registered stage) | 84,386,755,334 | 82,822,082,701 | −1,564,672,633 (−1.854 %) | (see below) | |
| xz, 12 commands (image) | 49,619,823,268 | 49,559,417,188 | −60,406,080 (−0.122 %) | ≤ 0.2 % | HELD |
| nab (image) | 7,154,811,027 | 7,152,013,863 | −2,797,164 (−0.039 %) | ≤ 0.06 % | HELD |
| imagick (image) | 94,485,956 | 94,474,958 | −10,998 (−0.012 %) | ≤ 0.06 % | HELD |
| mcf (image) | 26,644,261,994 | 26,644,119,888 | −142,106 (−0.0005 %) | ≤ 0.06 % | HELD |
| lbm (image) | 6,092,401,820 | 6,092,401,769 | −51 | ≤ 0.06 % | HELD |

**The perlbench miss is in the pre-registration, not the decode.**
- The prior's perl row, 2.138 %, is P1's full test: `500.perlbench_r-test-sw`, 84,271,470,274 instructions
  (plans/2026-11-21-auipcgp-prototype.md:65).
- The PREREG attached that band to the makerand stage, an input the prior never measured.
- On the input the band came from, Line B's test.pl window reads −1.854 %, inside 1.5-2.8 % and 0.28 points under P1's
  2.138 %.
- makerand's −7.495 % has no prior. It is not attributed by function here.

**Against P1 row by row:** gcc −1.355 % (P1 −1.356 %), xz −0.122 % (−0.122 %), nab −0.039 % (−0.039 %), imagick
−0.012 % (−0.011 %), mcf −0.0005 % (−0.001 %), lbm 0 (0): equal to P1 within 0.001 points. perl's test.pl is the
one row that differs: −1.854 % against P1's −2.138 %. Line B's test.pl window is whole-user, P1's row is not
necessarily the same window, and the binaries differ, so the 0.28 points are not attributed.

## The gap-batch kit's auipcgp images on the twin (harness tests, not measurements)

c4/agpkit/build.sh built the kit's auipcgp images (b):
- **The natives:** each campaign overlay with only its natives replaced by B5TL1D1G (dev's compiler, B5TL1's flags +
  `+cap-auipcgp`). The overlays are SP-B5TL1-g4mk, g1b, g2i and the gcc train kit's gtr/ovl/CF.
- **The payloads:** relinked as build-campaign.sh relinks, fpga-final for CF and fpga-final-spatial for CS.
- **The overlay check:** every non-native file equals its source and every native equals the arm; 0 mismatches.

| | CF (b42c8c644 kit) fw_payload.bin | CS (14f2ef81a kit) fw_payload.bin |
|---|---|---|
| g4mk | 83263fcba6a50e5f | 1ff6f72a3c5a4877 |
| g1b | 2cc4bc4349928d1e | 60f3f7f66a736f43 |
| g2i | aa3db6dbf1c6bed8 | c1533d91f7ce987e |
| gtr | c59c5ac3fcb3704e | 97cbe1069cd79f9b |

**Each was replayed** by c4/agpkit/twin.sh under the QEMU lock: run-trap-q-long.sh, fw-y, 962M, the overlay's own
init and the payload's Image. The QEMU was the auipcgp twin:
- CF: qemu-crv-agp;
- CS: qemu-spatial-agp, with x-capstone-spatial-only=on;
- both with x-capstone-auipcgp=true, added by the qemu-agp-{cf,cs}.sh wrappers.

**Each was compared** by c4/agpkit/compare.py with the campaign's own twin replay of the same overlay (run-camp-<p>-<g>,
or run-gtr-<p> for gtr). The comparison covers each stage's @@SPEC-HASH set with tick lines removed, its rc, and
sublet faults.

**All eight replays: every stage EQUAL, rc 0, "TRAPTEST: done", 0 sublet faults** (compare rc 0):
- g2i: imagick, 8 lines;
- g4mk: perlbench, 557;
- gtr: gcc train01, 5;
- g1b: mcf 5, lbm 4, nab 5, xz 26.

**Checks behind the EQUAL:**
- **The comparison can fire:** the CF gtr log with gcc's .s hash replaced reads DIFFERS.
- **The images carry auipcgp:** B5TL1D1G's cpugcc_r.full holds 75,790 opcode-0x2b instructions, the registered static
  site count. B5TL1D1's holds 0. Both were counted from llvm-objdump's raw bytes.
- **The decode was on:** on a twin without it, auipcgp is an illegal instruction. Correct outputs with no trap
  therefore show it.

## CF-AGP-ft: perl's full test with auipcgp, for the gap-batch seal 8cce17865 (2026-12-04, the runtime lane's request)

**The pair.** The runtime lane's gbF2 runs perl's full test (makerand.pl and test.pl):
- (a) the nested lane's CF full-test image d21ba0b53db1224a, unchanged;
- (b) CF-AGP-ft, which differs from (a) only in perlbench's native.

**The image (b).** fw_payload.bin db0e1010028da0fbbd0139c4696184960b02f09225df22ea54c61cfb26bc22ea, 21,662,216 B; Image
709bd567e3cbefb6.
- It was built by the nested lane's make-payload-ft.sh recipe, on private copies of its kcf tree and its ovl1/cf
  overlay (c4/agpft), with FW_FAST_RDTIME=y, keep-tags and caplifive-b5b2.dtb; fast-path-refs=2.
- The kernel's .config differs from fpga-final's only in INITRAMFS_SOURCE. vmlinux.o's .text (c63b02447a9b572c) and
  .head.text (410d6f36805be3e7) are byte-equal to (a)'s pselect6-loader kernel.
- Of the overlay's 567 files, exactly one differs: stage/bin/native/perlbench_r_base.native, f3c8c80d71844564 →
  B5TL1D1G's b6be0c481f26c99e, mode 0775 as before.
- B5TL1D1's perlbench is byte-identical to f3c8c80d (strip.dom f3c8c80d71844564, full 4ce92612b4d8f9cc), so (b)
  differs from (a) by +cap-auipcgp alone, on dev's compiler 256ba50b8238. llvm-objdump counts 17,478 opcode-0x2b
  instructions in D1G's perlbench_r.full and 0 in D1's.

**The twin (admission evidence).** It ran by the nested lane's twin-ft.sh recipe (the payload's own Image, base rootfs
plus the overlay as initrd, fw-y fw_jump, 962M) under the global QEMU lock, 12:13-12:41 host time:
- the QEMU was qemu-crv-agp 8fff52dad8e05ed8 through qemu-agp-cf.sh 678231e46cf2e33d, which adds
  x-capstone-auipcgp=true;
- the initramfs was fdce240d2ee919b0.

It reads exactly as (a)'s twin (twin-ft1cf, the nested lane's pre-registration):

| | (a) twin-ft1cf | (b) twin-agp1 |
|---|---|---|
| psel, native and protected | fails=0, rc 138 / 138 | fails=0, rc 138 / 138 |
| makerand.out | 539d02dc10fabf70 (SPEC's) | 539d02dc10fabf70 |
| test.out | d9e88cdc9c12ac02 | d9e88cdc9c12ac02 |
| test.err | 94638056a9848704 | 94638056a9848704 |
| both commands rc | 0, 0 | 0, 0 |
| sublet faults | the leaky-magic.t one (pid 241, cause 28, pc 0x3ff7c01498) | the same |
| grader v2 | perlbench MISS, specdiff 1/2 (test.out's leaky-magic.t line) | the same |

- (b)'s fault has a different ra and a smaller code window (0x3ff7e40000 against 0x3ff7e51000). That fits a
  different, smaller binary.
- The decode was used, as in the kit replays: on a twin without it, auipcgp is an illegal instruction.
- **On silicon:** 8cce17865 decodes auipcgp. gbF's bare session read b5b2-auipcgp-smoke as `SV 800042B8 0 80004000
  2B8 0 0`, with `…-gap_8cce17865.bit` resident in its chain.log; both were read here.

## What this does not show

- The decode on silicon, and its synthesis: rtl's batch, after lint, the sweep and the claim-auditor.
- Time.
- x264, which is not in the count boot (P1: 0.072 %).
- Where makerand's removals fall, by function.
