# auipcgp on Line B's images: the twin instruction count (pre-registration, 2026-12-03)

Written by the compiler lane before the boot.
- **Why now:** the lead put auipcgp on the lever list. rtl accepted the encoding as specified (isa.md:76-98: custom-1
  0x2b, U-type, `scc rd, x3, pc + (imm20 << 12)`) for its batch bitstream.
- **What this measures:** how many user instructions it removes from B5TL1's SPEC stages on the trap twin.
- **The prior** is P1's prototype, AGP2 (plans/2026-11-21-auipcgp-prototype.md:166-174): perlbench 2.138 %, gcc
  train01 1.356 %, xz 0.122 %, x264 0.072 %, nab 0.039 %, imagick 0.011 %, mcf 0.001 %, lbm 0.

## Images

Both arms: dev's compiler (llvm-devf048, clang 256ba50b8238, whose compiler sources equal dev f048bd1362e6), on B5TL1's
pinned SDK, with the measured default's flags (tests/measured-codegen-default).
- **B5TL1DV:** check 1 of that PREREG: 10 of 11 executables byte-identical to B5TL1A0, gcc attributed.
- **B5TL1DVG:** B5TL1DV plus `+cap-auipcgp` in sdk.json's codegen. The capstone-cc wrapper accepts a target feature
  only from the profile's codegen.
- **auipcgp sites, static:** perlbench 17,478, gcc 75,790, x264 2,045, xz 570, mcf 51.

## The twin

qemu-crv's source (3a9fc391678e, sublet/interruptible-crevoke) plus P1's auipcgp decode, cherry-picked as e21859f4cc
in c4/qemu-crv-agp.
- **The conflicts** were resolved to keep the trap twin's code and add only the auipcgp lines: the property and
  cfg.capstone_auipcgp. scc's body is factored out as capstone_scc_cursor; with rs2's value as the cursor and GETPC()
  as ra, it equals the twin's helper_csscc.
- **The binary:** 8fff52dad8e05ed8, run with `x-capstone-auipcgp=true`. Otherwise lbcount's command: trapk-749fed26,
  fw-y, -m 963M, capmix3 at shift 4.
- **One boot, the same seven stages per arm, DV first:** gcc train01 (the gcc train kit's CF stage); perlbench
  makerand; mcf, nab, lbm, xz and imagick (B5TL1's board stages).

| file (c4/agp/count) | sha256 (first 16) |
|---|---|
| initramfs | c8f99abfcfbb2a67 |
| make.sh | cac1644378db5ee3 |
| drive.py | af058e0ffbf6c138 |
| agpcount.py (lbcount2.py with each stage's ELF from its arm prefix, LBC_SHIFT=4) | 389009c1d8ca0a3c |

## Predictions

1. **Reader control:** B5TL1DV-538.imagick_r reads 94,485,868 ± 3,000 image instructions. DV's imagick equals
   B5TL1A0's byte for byte, and B5TL1A0 differs from B5TL1 only in SHRINKTO immediates.
2. **Outputs equal** between the arms on every stage. auipcgp on this twin runs scc's own body.
3. **Instructions removed, DVG against DV,** within the P1 prior widened to ±30 %:
   - perlbench 1.5-2.8 %;
   - gcc train01 0.95-1.8 %;
   - xz at most 0.2 %; nab, imagick, mcf and lbm at most 0.06 %;
   - none added on any stage.

## What it decides

auipcgp's instruction saving on the images Line B measures, which goes beside rtl's batch bitstream:
- **Time** comes from the board, once the batch seal exists.
- **The cycle side:** b5b2-optab's +1.63/op for back-to-back FLU ops on one rs1 applies to `scc x, gp` today. Under
  rtl's F1 fix a NONLIN gp neither claims nor writes x3, so back-to-back auipcgp pays nothing (rtl, 2026-12-03).

## What this does not show

- Time or CPI.
- x264, which is not in this boot.
- The RTL's decode, which rtl's directed test covers.

## Amendment 1 (2026-12-03, before any run): the RTL directed test and its predictions

rtl's decode is capstone-ariane gap-auipcgp 25d01362b, on gap-batch 1002951fd = b42c8c644 + F1-A + F2 + b5b2-optab.
- custom-1 is emitted as SCC with rs1 = x3 and rs2 = x0, and the cursor pc + sext(imm20 << 12) is formed in decode.
- +define+CAPSTONE_NO_AUIPCGP makes custom-1 illegal again.

**The directed test:** branch compiler/auipcgp-directed, 5206d5adb, `b5b2-auipcgp.S`, in testlist_capstone.yaml.
- Setup: M mode, the debug-mint scaffold, gp NONLIN over [buf, buf + 4096).
- **Decoded from the assembled bytes before the run:**
  - every `.insn u 0x2b`'s rd and imm20;
  - each %pcrel_hi/%pcrel_lo pair lands exactly on its symbol: (a) xword = buf + 0x128, (c) buf, (e) far = buf + 8192;
  - the three sign-extension immediates 0x80000, 0xfffff and 0x7ffff.

| arm | what it does | predicted |
|---|---|---|
| (a) | auipcgp + cincoffsetimm %pcrel_lo (the compiler's shape) against lla + scc | cursor, start and end differences 0, 0, 0; type 2 (NONLIN); ld through each 0x5a5a, 0x5a5a |
| (b) | auipcgp against auipc one instruction earlier, same immediate | 4, 4, 4 |
| (c) | LINEAR gp | gp's cursor after the move 0; rd's type 1 (LINEAR); rd − buf 0 |
| (c) | SEALED gp, UNINIT gp | one trap each, mcause 0x1a |
| (d) | 128 × 8 back-to-back auipcgp, against addi and scc gp (optab's two-pass, 64-byte-aligned window) | auipcgp within 1 % of addi, and scc within 1 % of addi: F1-A on a NONLIN rs1 claims nothing. Without F1-A both would read about +1.63 cycles/op (b5b2-optab). |
| (e) | auipcgp outside gp's window, then ld | 0 traps across the auipcgp; 1 across the ld, mcause 0x1c (28, as b5b2-uprot reads a tagged out-of-bounds ld). If M mode checks no bounds, the ld reads 0 traps: reported, not a decode failure. |
| — | the trap count at the end | 3 |

**Control:** with +define+CAPSTONE_NO_AUIPCGP every auipcgp traps (illegal instruction, mcause 2), and the count rises
by the number executed: at least 2,056. That is 1 in (a), 3 in (b), 3 in (c), 2 × 128 × 8 = 2,048 in (d)'s loop and 1
in (e). The 16 auipcgp sites in the source are not that number.
