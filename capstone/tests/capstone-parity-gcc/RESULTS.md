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
- **attr.py:** executed instructions attributed to one ELF from a mixpcw profile (by address and bytes); takes the
  `pcfunc_lib.py` directory as its first argument.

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

## The final native set (Amendment 3)

**Summary:**
- Every native with both options keeps its outputs, and the 12-image kit replays as lp64dkit's did.
- Instructions move by under ±0.004 % on lbm, imagick and nab; mcf is unchanged; perl falls by 0.31 % (recipe a) and
  0.40 % (recipe b). xz rises by 0.096 %, all in one function (below).

**Controls** (`strip.dom` sha256, first 16 hex digits):

| native | LP64D | LPC | LPF |
|---|---|---|---|
| mcf | 29800a788c58d004 | same | **same** (the options do not touch mcf) |
| lbm | f35aec513dd56a90 | same | 768d148c21cb5e24 |
| imagick | c3094510b4a11586 | same | 6ca35de3dc795b4e |
| nab | 820a269bad78e527 | same | 319155be676fe737 |
| xz | 3c76c3e3afceeb5f | same | d24e7b8947b42ecc |

Recipe a: LPCA's perl equals LP64DA's (3b289222e21f0b90), and LPCA's x264 equals LP64DA's (67f48b1da3939c26). LPFA's
perl is d54f04eb3bc8d212 and its x264 aa5c71fecc5e9a21. So the move from llvm-c9 to llvm-parity changes neither.

x264w's build replays recorded compile lines that carry B5TL1's flags, not the arm's extra flags, so a first LPFA x264
came out identical to LPCA's. build-x264w.sh now takes the options in `XFLAGS`, appended after the compiler on every
compile line; all 96 lines of LPFA's build carry both.

**Counts** (run-pc3.sh, mixpc, census footings; outputs by outcmp.py):

| stage | control | instructions (control) | LPF | change | outputs |
|---|---|---:|---:|---:|---|
| lbm | LP64D | 6,092,404,134 | 6,092,404,132 | −0.0000 % | SAME |
| imagick | LP64D | 94,121,698 | 94,118,464 | −0.0034 % | SAME |
| nab | LP64D | 6,557,048,610 | 6,556,926,438 | −0.0019 % | SAME |
| xz | LP64D | 49,559,418,584 | 49,606,837,652 | **+0.0957 %** | SAME |
| perl makerand, recipe a | LPCA | 3,094,630,202 | 3,085,123,907 (LPFA) | −0.307 % | SAME |

**xz's rise is `-capstone-no-pre-lla`'s.** LNP's xz equals LPF's (d24e7b89) and LTF's equals LP64D's (3c76c3e3). The
+47,419,212 instructions all lie in lzma_lzma_optimum_normal. Its code shrinks from 2,272 to 2,266 instructions, but
its `auipc` count rises from 2 to 3: an address PRE had built once is now built where it is used, on an executed path.
So the option's rule is broader than the cost it targets. A narrower rule, exempting a PseudoLLA only when the hoist would hold it in a
callee-saved register across a call, is the follow-up; it is not built.

**Kit** (lpfkit: lp64dkit's build-agp.sh and build-ft-x264.sh with the natives swapped; replayed on twin.sh's twin):

| image | CF | CS |
|---|---|---|
| g4mk (perl) | PASS | PASS |
| g2i (imagick) | PASS | PASS |
| gtr (gcc) | PASS | PASS |
| g1b (lbm, nab, xz, mcf) | PASS on all four | PASS on all four |
| ft (perl full test) | FT-READ-GATE PASS, test.out d9e88cdc | FT-READ-GATE PASS, test.out d9e88cdc |
| x264w | x264 grader PASS | x264 grader PASS |

grade-spec-chain-v2 reads MISS on ft and x264w, as it does on lp64dkit's own replay: those two images are graded by their
own gates. The ft gate was checked to fire first: without the `results-ft.py rc=` line it returns NO DATA (rc 2).

**The timer (c) set** (lpfkit-sc) is the same 12 images with the `_sstc` DTB. Every payload carries `rv64imafdc_sstc`.
The initramfs has the same entries, contents and modes as the replayed image's. The only other differences are the
swapped natives' cpio mtimes, and therefore the Image's gzip'd initramfs. On ft, vmlinux `.text` and `.head.text` are
equal. So the replay covers their software.

**Predictions, graded:**

| prediction | reading | verdict |
|---|---|---|
| LPC equals LP64D's `strip.dom` on all five (70 %) | equal on all five | held |
| LPF within ±0.5 % on each of the five, none rising by more than 0.1 % | largest move xz +0.0957 % | held (xz just inside) |
| outputs SAME | SAME on all | held |
| LPCA within ±1 % of LP64DA on makerand | byte-identical | held |
| LPFA against LPCA −0.2 to −0.6 % | −0.307 % | held |
| all 12 kit images pass | 12 of 12 | held |

**Does not establish:** cycles on any stage but gcc train01, which runtime measured on silicon (LPF at 0.98819 of LPC).

## x264's run-phase instructions on the twin (Amendment 4)

Four boots, one per arm, under the QEMU lock, 2026-12-11 21:30 to 2026-12-12 03:38 SGT. Every boot reads `@@QSTEP-END rc=0`
and `@@SPEC-END 1 run … rc=0`. The count is `attr.py` over each boot's mixpcw profile, with the image's own x264 ELF.

| arm | native | x264 instructions | / PLM |
|---|---|---:|---:|
| LPF | aa5c71fecc5e9a21 | 506,545,804,266 | 0.99047 |
| D7 (Dec-7 lp64) | 0dcbce43a7be0d65 | 506,602,146,926 | 0.99058 |
| LPD (lp64d, no parity options) | 67f48b1da3939c26 | 506,608,373,206 | 0.99059 |
| PLM | fe7092b29993f6e5 | 511,420,539,080 | 1 |

LPF/LPD −0.012 %, LPD/D7 +0.001 %, LPF/D7 −0.011 %. The Full native executes 0.95 % fewer x264 instructions than Plain's, and
it did so on Dec-7 as well: the run-phase count barely moved between Dec-7 and LPF.

**Attribution.** In each Capstone window, 1,396 instructions are not x264's (smoke.dom). Plain's window also holds the gen
command: 24,049,704,998 instructions match ldecod only, 482,864 match both ELFs at the same address (0.00009 % of x264's
count), and 1,098 match neither. With a wrong ELF the script exits 1.

**Outputs** (outcmp): LPF, LPD and D7 are SAME. LPF against PLM is DIFFERENT, in `log.dec` only, the gen command's ldecod
log. Every x264 output is identical on all four: `BuckBunny_New.264`, the five `frame_*.yuv`, and the run's `.err` and `.out`.
`log.dec` already took both hashes on Capstone boots: a6d82ed5 on lp64dkit's lpd-CF-x264w grading, f05197f0 on lpfkit's
lpf-CF-x264w.

**Predictions, graded:**

| prediction | reading | verdict |
|---|---|---|
| LPF/PLM between 0.97 and 1.03 | 0.9905 | held |
| LPF within ±0.5 % of LPD | −0.012 % | held |
| LPD within ±1 % of D7 | +0.001 % | held |
| ambiguous Plain instructions under 0.1 % | 0.00009 % | held |
| outputs SAME across the four | SAME except Plain's `log.dec`, a gen-phase file that varies between Capstone boots | failed as written; no x264 output differs |

**Does not establish:** cycles, or why silicon moved from 1.009 (Dec-7) to 0.9993 (VC4K-C). The instruction count does not
account for that move.
