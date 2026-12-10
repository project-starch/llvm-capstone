# Two Capstone-only codegen parity fixes on gcc train01: results (2026-12-10)

Pre-registration: PREREG.md (97733274761e, Amendment 1 at b86450705a0b, both pushed before any arm was built or
counted). One twin boot per arm with hot-text-order's run-ic.sh (mixpc, L1I 32 KiB 8-way with 64 B and 16 B lines,
16-entry ITLB) on the r7-F gcc footing.

## Summary

- **Both fixes hold their mechanism, keep gcc's outputs, and cut instructions.**
- **LNP** (`-capstone-no-pre-lla`) cuts **−0.838 %** of instructions. That is beyond the predicted −0.15 to −0.6 %, in
  the good direction.
- **LTF** (`-capstone-cap-addr-trunc-free`) cuts **−0.583 %**.
- **LPF** (both) cuts **−1.291 %**.
- **Outputs:** SAME as the control on all three, with 0 faults.
- **This is instructions, not time.** What the change is worth in cycles, and so in Full/Plain, is a board question
  (Does not establish, below).

## The control

LPC (llvm-parity, options off) was to equal LP64D's `cpugcc_r.strip.dom` byte for byte. **It does not:**
- toplev.o's `__VERSION__` string records the compiler revision;
- all 12,575 functions are mnemonic-identical to LP64D's;
- its outputs are SAME as LP64D's;
- it executes 6,612 fewer instructions (5e-7).

As the pre-registration specifies for this case, every arm is graded against **LPC**.

## Counts (instructions from mixpc; L1I and ITLB misses per 1,000 instructions, user window)

| arm | instructions | vs LPC | L1I 64 B | L1I 16 B | ITLB | outputs |
|---|---|---|---|---|---|---|
| LP64D (step A) | 12,063,094,435 | +6,612 | 6.3358 | 10.176 | 2.9171 | (reference) |
| LPC | 12,063,087,823 | 0 | 6.3450 | 10.196 | 2.9178 | SAME as LP64D |
| LNP | 11,962,018,415 | −101,069,408 (−0.838 %) | 6.2226 | 9.859 | 2.9942 | SAME |
| LTF | 11,992,724,495 | −70,363,328 (−0.583 %) | 6.4034 | 10.043 | 3.1626 | SAME |
| LPF | 11,907,336,552 | −155,751,271 (−1.291 %) | 6.0969 | 9.836 | 3.0169 | SAME |

**Executed classes** (sppar.py; every executed address decodes against the arm's ELF, 0 mismatches):

| arm | `stc` sp-based | `ldc` sp-based | `auipc` | calls |
|---|---|---|---|---|
| LPC | 956,377,555 | 970,979,039 | 157,805,797 | 186,147,205 |
| LNP | 938,173,201 (−18.2 M) | 950,098,132 (−20.9 M) | 126,949,682 (−30.9 M) | 186,147,205 |
| LTF | 943,418,056 (−13.0 M) | 958,038,596 (−12.9 M) | 153,794,627 (−4.0 M) | 183,728,816 (−2.42 M) |
| LPF | 929,916,985 (−26.5 M) | 941,860,972 (−29.1 M) | 127,012,651 (−30.8 M) | 183,728,816 (−2.42 M) |

**Where the instructions move** (per-function executed instructions against LPC):
- **LNP** changes 462 functions: −101.5 M against +0.4 M.
  - The largest: bitmap_elt_ior −34.3 M, bitmap_ior_into −14.3 M, record_reg_classes −5.0 M, df_install_ref −4.7 M,
    constrain_operands −2.6 M, cleanup_cfg −2.5 M and bitmap_ior −2.5 M.
  - So PRE of PseudoLLA was costing well beyond the one function it was found in.
- **LTF** changes 16 functions, all but one in bitmap.c.
  - Out: bitmap_element_allocate −82.6 M (no longer exists), bitmap_elt_ior −43.4 M, bitmap_ior_into −38.5 M and
    bitmap_and −7.1 M.
  - In: bitmap_elt_insert_after +56.0 M, bitmap_set_bit +24.8 M and bitmap_copy +19.7 M.
  - bitmap_elt_insert_after is no longer inlined at 9 sites (see the remark diff) and now runs as a function of
    its own.
- **LPF** changes 469 functions, −155.8 M in all. That is 91 % of the sum of LNP's and LTF's changes (−171.4 M).
  - The overlap is bitmap_elt_ior, which both fixes shrink.

## Mechanism

- **LNP:** bitmap_elt_ior's entry block has no `auipc`. The function saves 6 registers with `stc`, against LPC's 8.
- **LPF:** bitmap_elt_ior saves 4, as Plain does.
- **LTF:**
  - bitmap_element_allocate has no symbol and no call site left; LPC has 18.
  - The inliner reports it inlined into bitmap_copy, bitmap_elt_insert_after, bitmap_set_bit and bitmap_set_range,
    which are Plain's four sites.
- **Remark diff over all of gcc** (remdiff.py):
  - Each arm's 387 compile commands were re-run with `-Rpass=inline -Rpass-missed=inline`.
  - **27 callers change a decision** under LTF.
    - Newly inlined: string_appends at 15 sites, bitmap_element_allocate 4, bitmap_elt_ior 2, add_tlist 2,
      lambda_body_vector_new 2 and _cpp_append_extend_buff 1.
    - No longer inlined: bitmap_elt_insert_after 9 and bitmap_copy 3.
    - The callers are in bitmap.c (14), cplus-dem.c (9), lambda-code.c (2), c-common.c (1) and cpp_lex.c (1).
  - **LPF's remarks equal LTF's exactly,** as they must, since no-pre-lla acts after inlining.
  - **Caveat:** with `-Rpass` on, alias.o's code differs from the real build's. Without it, alias.o matches. The other
    385 objects match the arm's own in `.text` (16 of them have no code), so the remark diff describes alias.c's compile
    slightly off.

## Predictions, graded

| prediction | reading | verdict |
|---|---|---|
| LPC equals LP64D byte for byte | differs in `__VERSION__` only; outputs SAME | missed as written; re-based on LPC as specified |
| LNP −0.15 % to −0.6 % | −0.838 % | missed (larger) |
| LNP: bitmap_elt_ior about −34 M | −34.3 M | held |
| LNP: sp-based `stc`+`ldc` fall ≥ 15 M | −39.1 M | held |
| LTF −0.1 % to −1.0 % | −0.583 % | held |
| LTF: L1I within ±5 % of LP64D | 6.4034 against 6.3358 (+1.1 %) | held |
| LTF: ≥ 50 functions change an inlining decision | 27 | missed (narrower) |
| LPF about the sum | 91 % of the sum | held |
| outputs SAME on all | SAME, 0 faults | held |

**Not predicted:** under LTF, ITLB misses per 1,000 rise from 2.9178 to 3.1626 (+8.4 %); LPF's rise to 3.0169. These
are the model's 16-entry figures. Whether they matter in cycles is unmeasured.

## Does not establish

- **Cycles.** The silicon cost of a callee-saved store or reload is unmeasured. A tag-burst probe on silicon reads
  saturated stores at about 14 cycles each, and short bursts at gcc's density at no measurable cost. So the
  instruction cut is not a cycle cut by any fixed factor.
- **Any stage other than gcc train01.** LNP touches every function with a PRE'd PseudoLLA, and LTF every capability
  address read, so other programs move too, in either direction.
- **Plain.** It is not rebuilt with llvm-parity. 387 of Plain's objects compile byte-identically with the options off
  and on (hto/par/plainid), which shows only that the options cannot reach RISCV codegen.

## Files

- **sppar.py:** executed-class counts from a mixpc profile, decoded with llvm-objdump. It takes the directory of the
  mixpc profile reader (`pcfunc_lib.py`) and an LLVM bin directory as arguments.
- **remdiff.py:** per-caller inline-decision diff between two remark directories.

## perl (Amendment 2): LPF against LPC

Two boots per arm on the twin, one after the other:
- makerand: run-ic.sh, run-F footing;
- the full test: run-ft.sh, ovl1/cf overlay, census footing.

LPC's perl equals LP64D's byte for byte (2186c397ab17b50b; perl records no compiler version). LPF's is ba409ffa4881319e.

| stage | LPC instructions | LPF instructions | change | outputs |
|---|---:|---:|---:|---|
| makerand | 2,862,681,263 | 2,851,275,465 | **−0.398 %** (−11.4 M) | SAME (outcmp), makerand.out 539d02dc |
| full test | 82,520,048,109 | 81,633,677,458 | **−1.074 %** (−886.4 M) | SAME (outcmp, 560/560 hash lines); test.out 5c09361d on both |

**test.out on this footing** is 5c09361d, not silicon's d9e88cdc. The difference is t/op/sselect, which fails on this twin
footing for any perl image, the shipped lp64 build included (c4/spec8/board/G-CRVCLPD-KL-sstc/TWIN-CTL.txt). The kit
twin's footing passes it.

**Predictions, graded:**

| prediction | reading | verdict |
|---|---|---|
| LPF −0.2 % to −1.5 % on both stages | −0.398 % and −1.074 % | held |
| makerand.out SAME | SAME | held |
| test.out equal to LPC's | equal | held |
| makerand L1I within ±5 % of LPC's | 0.0584 → 0.0797 per 1,000 (+36 %) | missed |

**The L1I miss is placement noise at a tiny level.** makerand misses about 0.06 per 1,000 instructions. Six pad-shifted
LP64C/LP64D images of the same code span 0.057 to 0.113, so a link change moves it by more than ±5 % either way.
The same holds for the 16-entry ITLB model, more sharply. LPF's makerand reads 17.2 M window misses against LPC's 0.17 M,
the capacity cliff that three of those six pads also hit (16-17 hot text pages). Neither model figure says anything about
LPF's code.

**Does not establish:** cycles, as for gcc.
