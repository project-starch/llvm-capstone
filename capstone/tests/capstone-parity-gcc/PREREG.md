# Two Capstone-only codegen parity fixes, counted on gcc train01: pre-registration (2026-12-10)

**The ask** (runtime lane, toward the lead's per-stage Full/Plain ≤ 1.30; gcc train01 reads 1.3051 timed under (c)):
restore two places where Capstone's compiler departs from Plain's behaviour on the same source. This is parity, not new
optimisation: each change applies to the Capstone backend only and is off by default.

## (2) A cold-path address hoisted into entry: bitmap_elt_ior

**Reading:**
- In LP64D's gcc, bitmap_elt_ior's entry computes the two `fancy_abort` string addresses (`auipc`+`addi` into s4/s5)
  and saves s0-s7 (8 `stc`).
- Plain's entry saves s0-s3 and builds those addresses only in the abort blocks.
- On the step-A twin profiles (hot-text-order), the function is entered 4,285,216 times on Capstone and 3,987,691 on
  Plain, and runs 251.3 M instructions against 157.2 M.

**Cause, found by recompiling bitmap.c with LP64D's exact command,** which reproduces the arm's bitmap.o byte for byte:
- MachineCSE's PRE moves `PseudoLLA @.str` and `PseudoLLA @.str.1` from the abort blocks into `bb.0.entry` (machine
  IR printed before and after machine-cse).
- **The abort blocks are not cold to the compiler on either arm.** SPEC's include/ansidecl.h, under
  `#if defined(SPEC)`, defines ATTRIBUTE_NORETURN (and every other attribute) as empty for any compiler. So the edge
  into `fancy_abort` reads 37.5 %.
- **Plain is spared** because it builds an address from LUI, which is as cheap as a move and so never a PRE
  candidate, plus an ADDI that depends on it. Capstone's PC-relative PseudoLLA is one instruction with no register
  inputs, so PRE hoists it. PseudoLLA is also not rematerializable, so the hoisted address stays in a callee-saved
  register for the whole call.
- `-mllvm -disable-machine-cse` on bitmap.c removes the entry `auipc` pair and two saves (8 → 6 `stc`; Plain has 4).

**Fix:** `-mllvm -capstone-no-pre-lla`.
- A new TargetInstrInfo hook, `isPREExempt`, returns false by default for every target.
- MachineCSE's `isPRECandidate` asks it.
- Capstone answers true for PseudoLLA when the option is set.

**What the extra saves cost is not known.** rtl's directed sim on nb-full (capstone-ariane fsdld-probe 204bc7eb0)
first read the prologue stores as drain-bound at about 47 cycles per store. rtl then withdrew that magnitude:
- The testharness DRAM sits behind a delayer that holds one AXI item at a time, so the sim serialises writes
  whatever the core allows.
- What stands is that an FP save or restore costs exactly what an integer one costs.
- The silicon cost per store is unmeasured. This study counts instructions and executed stores only.

## (3) An inlining miss: bitmap_element_allocate

**Reading:** Plain inlines bitmap_element_allocate into bitmap_copy, bitmap_elt_insert_after, bitmap_set_bit and
bitmap_set_range. On Capstone it stays a call: 3,858,033 calls and 82.6 M instructions on the step-A profile.

**Cause, from `-Rpass(-missed)=inline` on bitmap.c:**
- The inline cost is 345 on Capstone against 315 on Plain, with a threshold of 325.
- The pre-inline IR differs by exactly six instructions:
  - Capstone reads a pointer's address as `trunc (ptrtoint ptr addrspace(200) to i128) to i64`;
  - Plain does it with one `ptrtoint ptr to i64`.
  - The base cost model charges each `trunc` 5 (6 × 5 = 30).
- In codegen each such read is a subregister copy (`COPY %x.sub_cap_addr`).

**Fix:** `-mllvm -capstone-cap-addr-trunc-free`. In Capstone's TTI only, a `ptrtoint` of an addrspace(200) pointer to
i128 whose every user is a `trunc` to i64 costs 0 (Amendment 1).

## The compiler

- Branch compiler/capstone-parity, based on 256ba50b8238: the commit of llvm-devf048, LP64D's compiler.
- The two options above are the only change: a TargetInstrInfo hook, MachineCSE, and the Capstone backend.
- Build: llvm-parity, with the configuration of llvm-devf048 (Release with assertions; clang and lld; X86, RISCV and
  Capstone).

## Arms (gcc only)

Each arm uses LP64D's flags and an SDK copy whose cc/ld are llvm-parity's, built by perf/cclever/build-arm.sh.

| arm | options |
|---|---|
| LPC | none. The control of the compiler swap: its `cpugcc_r.strip.dom` must equal LP64D's byte for byte, or the arms are re-based on LPC rather than LP64D. |
| LNP | `-mllvm -capstone-no-pre-lla` |
| LTF | `-mllvm -capstone-cap-addr-trunc-free` |
| LPF | both |

**Plain:** Plain's gcc objects (Plain-gpctl's compile commands, RISCV target) are compiled by llvm-parity's clang with
and without both options. Every object must be byte-identical across the two, which shows the options cannot reach
Plain-style code. Plain's arm itself keeps llvm-c9, as before.

## Checks and gates

Each arm boots once with run-ic.sh (hot-text-order's runner: mixpc, L1I and ITLB models) on the r7-F gcc footing.

1. **Outputs SAME** as LP64D (outcmp.py).
2. **Mechanism:**
   - LNP: bitmap_elt_ior's entry has no `auipc` for the abort strings, and fewer callee-saved `stc` than LP64D (≤ 6).
   - LTF: the inliner reports bitmap_element_allocate inlined into bitmap_copy, bitmap_elt_insert_after and
     bitmap_set_bit, as on Plain.
3. **Counts:** instructions, L1I (64 B lines) and ITLB per 1,000, against LP64D's step-A boot.
   - Executed `stc`/`ldc` with sp as base, the drain-bound class, are counted on both.
   - For LTF and LPF, the number of functions whose inlining decisions change is reported (a remark diff over all of
     gcc), since the cost change reaches every capability address read.

The deliverable is the counts and images. Whether a fix goes to a board pair is runtime's call.

## Predictions

- LPC equals LP64D byte for byte.
- **LNP:**
  - −0.15 % to −0.6 % instructions. bitmap_elt_ior alone would lose about 8 instructions per entry (2 `auipc`+`addi`
    and 2 `stc`/`ldc`), about −34 M or −0.28 %.
  - Other functions' PRE'd PseudoLLAs move too, in either direction.
  - sp-based `stc`+`ldc` fall by at least 15 M.
- **LTF:**
  - −0.1 % to −1.0 % instructions: the 3.86 M calls lose their call, return and frame.
  - L1I within ±5 % of LP64D, since more inlining grows the code.
  - At least 50 functions change an inlining decision across gcc.
- **LPF:** about the sum of the two.
- Outputs SAME on all.

## Does not establish

- Cycles, and the silicon cost of a store, which is unmeasured.
- Any stage other than gcc train01.
- Plain-side effects: Plain is not rebuilt with llvm-parity. Its arm keeps llvm-c9, and the object-identity check
  above covers only the options.

## Amendment 1 (2026-12-10, after the bitmap.c mechanism check, before any build or count of an arm)

The first implementation (97733274761e) costed the `trunc` as free. On bitmap.c that changed nothing: the inline cost
stayed 345. The base model already treats a trunc to a legal i64 as free. It charges the `ptrtoint`, because i128
is not a legal integer on the Capstone target.

- **The option now costs the ptrtoint as free,** when it converts an addrspace(200) pointer to i128 and every user is
  a `trunc` to i64.
- **Mechanism check, on bitmap.c with the rebuilt clang:** bitmap_element_allocate is inlined into bitmap_copy,
  bitmap_elt_insert_after, bitmap_set_bit and bitmap_set_range. These are Plain's four sites.
- **With the options off,** bitmap.o equals LP64D's byte for byte apart from `.comment`, which records the compiler
  revision. LPC's check is therefore made on `strip.dom`, which carries no `.comment`.
- **`-capstone-no-pre-lla` on bitmap.c:** bitmap_elt_ior saves 6 registers with `stc` instead of 8.

## Amendment 2 (2026-12-10, after the gcc results at 4168b5123577, before any perl build was counted): perl

**The ask** (runtime lane): if the options land, the lp64d default uses them. So the perl full test, the other stage
at the 1.30 threshold, is counted too.

- **Arms:** LPC and LPF, perlbench_r built by build-arm.sh with each arm's flags. LPC is the control, as for gcc.
- **Boots:** two per arm, run one after the other, after the gcc pad checks.
  - makerand: run-ic.sh, run-F footing.
  - full test: mixcen's run-ft.sh (natperl harness, ovl1/cf overlay, census footing).
- **Checks:**
  - makerand.out SAME as LPC's;
  - the full test's test.out equal to LPC's;
  - instructions per stage, and L1I/ITLB on makerand.
- **Predictions:**
  - LPF executes fewer instructions than LPC on both stages, by 0.2 % to 1.5 %;
  - makerand's L1I within ±5 % of LPC's;
  - outputs as above.
- **Gate:** none. The deliverable is the counts and images, as for gcc.

## Amendment 3 (2026-12-10, before any build or count of it): the final native set

**The ask** (runtime lane, for the configuration recorded to reach ≤ 1.30): Full = vc4k seal + timer (c) + lp64d natives
with both parity options, confirmed as ONE configuration on both arms at N=3. Every Full and +Spatial row needs the same
software, so the whole native set is rebuilt with the options and checked against its control.

**Already seen when this was written:** perl makerand on the twin, LPF −0.398 % against LPC (Amendment 2's first boot pair).

The natives come in two recipes, as lp64dkit's kit uses them. Full and +Spatial share natives; only the payload's relink
differs (fpga-final against fpga-final-spatial).
- **Recipe b** (`+cap-auipcgp`, llvm-devf048 SDK): g4mk perl, g2i imagick, gtr gcc, g1b lbm/nab/xz/mcf, and Full's perl
  full test.
  - Arm LPF (llvm-parity with both options) for all eight of these natives. LPF's perl and gcc already exist.
  - Control: LP64D. LPC (llvm-parity, options off) is built for mcf, lbm, imagick, nab and xz to check it equals
    LP64D's `strip.dom`, as was checked for gcc and perl.
- **Recipe a** (no auipcgp, llvm-c9 SDK, arm LP64DA): +Spatial's perl full test and x264w on both payloads.
  - Arm LPFA: LP64DA's SDK copy with cc/ld from llvm-parity, and LPF's flags.
  - Arm LPCA: the same with the options off.
  - Moving recipe a from llvm-c9 to llvm-parity is a compiler change of its own (llvm-c9 2902712 is not an ancestor of
    256ba50). It is reported separately as LPCA against LP64DA. The options' effect is LPFA against LPCA.
  - x264w is built by c4/lp64d/x264w/build-x264w.sh.

**Counts** (run-pc3.sh, mixpc, on the mixcen census footings):
- LPF against LP64D on mcf, lbm, imagick, nab and xz; LP64D's missing controls (mcf, xz) run first.
- Perl makerand for LPCA and LPFA.
- x264 has no census footing, so its outputs are checked through the kit only.
- Outputs are compared by outcmp.py.

**Kit** (lpfkit, built as lp64dkit's build-agp.sh and build-ft-x264.sh build it, with only the natives swapped):
- 12 images: CF and CS of g4mk, g2i, gtr, g1b, ft and x264w.
- Each is replayed on twin.sh's twin and graded as lp64dkit's were:
  - grade-spec-chain-v2 on every image;
  - results-ft.py and ft-read-gate.py on ft;
  - the x264w grader on x264w.
- **Gate:** every image reads as lp64dkit's did: PASS on g-groups and x264w, FT-READ-GATE PASS on ft.

**Predictions:**
- LPC equals LP64D's `strip.dom` byte for byte on all five (70 %).
- LPF against LP64D: each of mcf, lbm, imagick, nab and xz within ±0.5 % of instructions, none rising by more than 0.1 %.
  Outputs SAME.
- LPCA against LP64DA perl makerand: within ±1 %.
- LPFA against LPCA perl makerand: −0.2 to −0.6 %.
- The kit: all 12 pass.

## Amendment 4 (2026-12-11, before any boot of it): x264's run-phase instructions on the twin

**The ask** (runtime lane): silicon reads x264 Full/Plain 0.9993 under VC4K-C, against 1.009 on Dec-7. Does the Full
native now execute about as many user instructions in the x264_r run command as Plain's, or fewer? Amendment 3 counted no
x264, which has no census footing.

**Images.** Each boots as is, one boot each under the QEMU lock. The twin uses its own Image with its own merged
initramfs as `-initrd`.

| arm | image | native |
|---|---|---|
| LPF | lpfkit-sc CF-SC-LPF-x264w | aa5c71fecc5e9a21 (LPFA) |
| D7 | Dec-7's CF-B5TL1-x264w | 0dcbce43a7be0d65 (LP64CA) |
| PLM | plainc PLM-SC-x264b | fe7092b29993f6e5 |
| LPD | lp64dkit CF-LPD-x264w | 67f48b1da3939c26 (LP64DA) |

**Count.** qemu-crv with mixpcw.so, which counts by (address, instruction bytes).
- Capstone: the trap-route cpu, fw-y, window [0x3ff0000000, 0x3ff8000000). Only the x264 domain and smoke.dom run there; ldecod
  (the gen command) is an ordinary process at low addresses.
- Plain: rv64 without Sstc, fw-n, window [0x10000, 0x800000), which ldecod and the shell share.
- An instruction counts when its bytes equal the image's own x264 ELF at (address − load offset). Plain slots whose bytes
  also equal ldecod's at that address are reported as ambiguous.
- The attribution script was checked on LPF's lbm profile: the right ELF matches all but 1,396 of 6.09 G; a wrong ELF exits 1.

**Predictions:**
- LPF/PLM run-phase instructions between 0.97 and 1.03.
- LPF within ±0.5 % of LPD, and LPD within ±1 % of D7.
- Ambiguous Plain instructions under 0.1 % of Plain's count.
- Outputs SAME across the four.

**Does not establish:** cycles, or why silicon reads 0.999.
