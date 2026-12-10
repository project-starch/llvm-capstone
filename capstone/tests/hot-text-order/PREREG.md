# Hot-text order on gcc train01, both arms: pre-registration (2026-12-10)

**The ask** (runtime lane, toward the lead's goal of Full/Plain ≤ 1.30 on every stage): use placement-policy's
never-run hot-text order as a performance lever on gcc train01. gcc reads 1.326 measured and about 1.305 estimated
under Sstc, so it needs about −0.4 %.
- The order: lld `--symbol-ordering-file`, built from each arm's own twin profile by one rule.
- The case for it, from runtime's nbhpm counts on gcc train01:
  - L1I misses are about 6 % of Capstone's overhead;
  - Capstone's text is about 1.4× Plain's;
  - Full takes 158.0 M L1I misses (11.959/ki) against Plain's 101.9 M (8.691/ki);
  - Plain takes 42.85 M ITLB misses (3.656/ki). Full's ITLB count was not read.

The board pairs, if any, would run on the nb seals: nb-full 8b8bb0ae8 and nb-plain 02aef4d75. Both have a 32 KiB,
8-way I$ with 64 B lines (capstone-ariane, the config packages at those commits) and 16 ITLB entries.

## What the twin can and cannot see

The coverage of the existing profiles (hotorder.py, below) shows how much code is hot:

| arm | profile | 90 % of executions | 99 % | 99.9 % | all executed | current span |
|---|---|---|---|---|---|---|
| Capstone LP64D | 12,063,094,407 | 546 functions, 1.35 MB | 1,500, 2.51 MB | 2,257, 2.91 MB | 4,026, 3.73 MB | 7.83 MB |
| Plain PLM | 10,845,791,490 | 553 functions, 1.13 MB | 1,504, 2.09 MB | 2,256, 2.39 MB | 4,003, 3.03 MB | 5.56 MB |

The hot code is about 40× the I$, so a whole-function order mostly compresses the PAGES the hot code occupies: about
7.8 MB down to 2.9 MB on Capstone. That is an ITLB effect more than a set-conflict effect, so the twin instrument
models both.

## The instrument

icwin.so (icwin.c, this folder) is placement-policy's icmark.c (93e6388763afc3d6) with three changes:
- **An address window:** the fetches that lie in `[lo, hi)` are counted as their own class. That is the stage's
  window, the one mixpc uses: Capstone [0x3ff0000000, 0x3ff8000000), Plain [0x10000, 0x800000). The gcc stages
  carry no mark HINTs. Every fetch, inside the window or not, goes through the one cache.
- **An ITLB model:**
  - 16 entries (InstrTlbEntries at both nb seals), fully associative, true LRU;
  - one lookup per instruction, on the page of its first byte: 4 KiB pages for user fetches, 2 MiB for kernel ones.
  - CVA6 replaces pseudo-randomly, and its kernel pages may be larger, so the absolute counts are a model's.
- **Parameterised geometry,** two models in each boot:
  - icwin.so: 32 KiB, 8 ways, 64 B lines (the nb seals). This is the PRIMARY reading.
  - icwin16.so, a copy so that the two load separately: 32 KiB, 8 ways, 16 B lines (b42c8c644, 904cd9c6b).

Unit test, ictest-win.c, with its output in ictest-win.out:
- icmark's four original cases hold;
- a windowed fetch counts in the window, and the upper edge counts outside it;
- a 4-entry TLB on 4 pages over 10 rounds misses 4 times, and on 5 pages 50 times;
- 8 kernel 4 KiB pages inside one 2 MiB page miss once.

The first draft of the 5-page case expected 50 and read 46, because the previous case's pages were still resident.
The test now resets the TLB between cases.

Runner: run-ic.sh, which is mixcen's run-pc3.sh with the two models added. Each boot uses its census run's own QEMU,
Image, firmware, -cpu and window, and has mixpc.so in the same boot, so every I$ reading carries its own instruction
count. The runner and the census tools carry host paths, so they are cited by hash and not committed.

## Step A: the instrument's positive control, before anything is built

Four boots on the existing gcc images, each with CTL=1 (the rebuilt initramfs must hold the census run's files):
- LP64D (Capstone, `cpugcc_r.strip.dom` 7a118d100a49b69e);
- PLM (Plain, `cpugcc_r` d11c11ae6c4a2727);
- a repeat of each, for the model's run-to-run noise.

Reading: the window's misses per 1,000 window instructions (MPKI) and its ITLB misses per 1,000 (TPKI).

**Rule A (go / no-go):**
- If the model shows Capstone's L1I MPKI at least 1.10× Plain's at 64 B lines (the board reads 1.38×), the model
  sees a Capstone excess and the build goes ahead.
- If it does not, the twin leg cannot answer gate 3. I report that to runtime and build nothing for it.

Predictions:
- Capstone/Plain L1I MPKI in [1.10, 1.8].
- Plain's L1I MPKI within [0.5, 2]× the board's 8.691/ki, and Plain's TPKI within [0.5, 2]× the board's 3.656/ki.
  These are calibration readings: they inform, they do not gate.
- The repeat spread of window misses is below 2 % on each arm.

## The rule (the order)

hotorder.py (this folder) reads an arm's own mixpc profile of gcc train01: LP64D's and PLM's census boots, the
profiles above.
- It maps each executed instruction to its ELF by the one load offset that makes every executed word equal the ELF's.
- It credits each to the function containing it.
- It writes the functions with a non-zero count, by count descending, ties by name.

Unexecuted functions follow in link order, which is lld's default for what the file does not name. A static name
shared by two functions merges in the profile, and lld places every symbol of that name at that rank.

## Step B: the arms (built only if rule A passes)

| arm | what |
|---|---|
| LFS | LP64D + `-ffunction-sections`, no order |
| LFO | LFS's objects relinked with `--symbol-ordering-file` from LP64D's profile |
| PFS | PLM + `-ffunction-sections`, no order |
| PFO | PFS's objects relinked with the order from PLM's profile |

- **Why a rebuild:** the existing objects have one `.text` each (combine.o: one), and lld orders input sections, so
  the order would move whole objects. The pairs are FS against FO, which isolates the order from the section split.
  FS is also counted against its control.
- **libc granularity:**
  - Plain's musl-matched libc.a has per-function sections: 1,304 of 1,347 members have more than one `.text`.
  - Capstone's libc-capstone-virtual.a has one `.text` in each of 1,349 members.
  - musl mostly keeps one function per file, so the rule reaches nearly the same granularity on both arms. The
    difference is recorded, not corrected.
- **Capstone's SDK (capstone-cc) refuses linker options outside its allowlist.**
  - LFO's own SDK copy adds `--symbol-ordering-file` to the options that take a value. The option names a list of
    symbols, not an input.
  - LP64D's SDK and every other arm's SDK are unchanged.
- **No `-falign-functions`:** placement-policy step 2's 256 B alignment did not remove pad sensitivity (RESULTS-step2).
- **After each FO link:**
  - read the linker's log for symbol-ordering warnings;
  - check with `llvm-nm -n` that the executed functions appear in the order file's sequence.
  - An order that did not apply makes the arm VOID.

## Gates (step B), on the twin

Each arm boots once with run-ic.sh on its stage's census footing, and its outputs are compared with outcmp.py.

1. **Instruction count.**
   - Capstone: LFS and LFO within ±0.001 % of LP64D, as runtime asked.
   - Plain: PLM's own boots move by up to 7×10⁻⁵ (gp-relax-lp64d PREREG), so a ±0.001 % gate cannot be read there.
     PFS and PFO must be within ±1×10⁻⁴ of PLM.
   - Plain links with relaxation, and the order changes call distances, so some calls may relax differently. A Plain
     change beyond the noise is attributed by counting relaxed calls in the ELFs (`jal` against `auipc`+`jalr`). It
     is then reported as part of the lever's effect on Full/Plain, not as a failure.
2. **Outputs** equal to the control's on every arm.
3. **The cache gate.** The order must remove MORE of Capstone's misses than of Plain's, per instruction:
   - ΔC = (misses of LFS − misses of LFO) / LFS instructions × 1,000;
   - ΔP likewise for PFS → PFO.
   - It passes on L1I at 64 B if ΔC − ΔP exceeds twice the larger repeat spread from step A, expressed in MPKI.
   - The same is computed and reported for the ITLB (TPKI). The ITLB alone passing is reported as such: it is the
     reading the board can also take (nbhpm event 3).

**Board (step C)** follows only on a gate-3 pass, on L1I or ITLB.
- It is a placement-controlled pair: several pad-shifted relinks of each FS and FO arm, since perl's relink band is
  4.1 % and gcc's is unmeasured.
- runtime builds HPM images (events 1, 3, 4, cycles, instret) and holds the slots.
- The design of step C is pre-registered separately, before its boots.

**Predictions (step B):**
- Gates 1 and 2 hold.
- The I$ effect is small: |ΔC| and |ΔP| each below 0.5 MPKI.
- The ITLB effect is larger in relative terms: FO removes 20-60 % of FS's TPKI on both arms.
- ΔC > ΔP on TPKI, since Capstone's hot code spreads over more pages today.
- Gate 3 on L1I: I put it at even odds.

**Perl full test:** after gcc's verdict, under an addendum.

## Does not establish

- **Cycles.** Neither the I$ nor the ITLB model prices a miss, and CVA6's replacement is not LRU.
- **A held-out input.** Each order is trained on the input it is measured on, train01. That is the same for both
  arms, so the comparison is fair, but the absolute gain is an upper bound for other inputs.
- **Branch predictors or the D$.** Placement acts on both through PC bits and moved rodata, and placement-policy
  step 1 found the twin's I$ unable to rank board placement.

## Tools, by sha256 prefix

| tool | sha256 | note |
|---|---|---|
| icwin.c | 5122a2b0d100d64d | |
| icwin.so | 710d4d09defc23c3 | icwin16.so is a byte copy |
| ictest-win.c | c0a93681b61e3860 | |
| hotorder.py | 0e303922d2941825 | |
| run-ic.sh | d01f309673077714 | not committed |
| mixpc.so | b7b6228a948c7506 | not committed |
| pcfunc_lib.py | 8c0eec3282a89c46 | not committed |
| outcmp.py | d62c4e1cfa791f99 | not committed |

## Addendum 1 (2026-12-10, after the step-B results, before any addendum-1 link was booted): rule (a), whole objects by twin count

The count-order rule failed (RESULTS.md, bf7b82e36e40). It scattered each compiler pass's functions and raised both
arms' I$ and ITLB misses, while the call relaxation it caused cut Capstone's instructions more than Plain's. The
runtime lane agreed to two further rules, each applied identically to both arms: (a) here, (b) a call-graph order
later. It also confirmed the domain's text is mapped with 4 KiB pages (THP is off), so the ITLB model's page size is
right for Capstone too.

- **Rule (a):** objorder.py (this folder) credits each executed instruction of the control's own profile to the
  input code section containing it, using the control's own lld map.
  - Files (objects, or archive members) are ordered by their total count, descending, ties by name.
  - Each file's code sections stay together, in their current order.
  - The order file names one symbol per section: the first one defined only once in the map.
- **No rebuild:** today's objects are relinked with the order (maplink.sh, not committed: host paths). A relink of
  each control with only `-Map` added reproduces the control byte for byte: LP64D's `cpugcc_r.full`
  9669874dcf7809c4, PLM's d11c11ae6c4a2727.
- **Capstone's SDK:** for the ordered link it is LP64D's copy with `--symbol-ordering-file` allowed (capstone-cc
  b27f047981febed5).
- **Orders:**
  - Capstone OF-cpugcc_r.txt (82114ed2c29d2905): 389 executed files, 408 lines; 8 sections have no unique symbol.
  - Plain OP-cpugcc_r.txt (fe5b9c7df1c9286d): 356 files, 395 lines; 4 sections have no unique symbol.
  - Every such section is at most 0x104 B: per-object `__capstone_cap_init` stubs and duplicated static helpers.
  - The files holding 90 % of executions shrink from a 7.79 MB span to 3.01 MB on Capstone, and from 5.54 MB to
    2.41 MB on Plain.
- **Arms:** LOO (LP64D's objects, ordered) and POO (PLM's objects, ordered).
  - Each is checked against the order: its map must place the executed files' sections in rank order.
  - Each boots once with run-ic.sh, and its controls are step A's LP64D and PLM boots.
- **Gates** (runtime's, as amended for this rule):
  1. Outputs SAME as the control.
  2. **Capstone's instruction drop beats Plain's:** (LOO/LP64D) / (POO/PLM) − 1 ≤ −0.2 %.
  3. **No Capstone regression:**
     - LOO's L1I (64 B lines) per 1,000 at most LP64D's + 0.015;
     - LOO's ITLB per 1,000 at most LP64D's + 0.0008.
     - Both margins are twice the larger step-A repeat spread.
  4. **The instruction delta is call relaxation only, on each arm:**
     - |ΔIN − Δ executed `auipc`| ≤ 1×10⁻⁵ of the control's count on Capstone;
     - on Plain, ≤ 1×10⁻⁴ of it (Plain's boot noise).
- **A pass on all four** goes to step C. runtime builds HPM gcc images (events 1, 3, 4) for a pad-shifted board pair,
  pre-registered separately.
- **Predictions:**
  - Gates 1 and 4 hold.
  - Capstone's instructions fall 0.05-0.30 %, Plain's 0.02-0.12 %, and gate 2 fails (the ratio moves by less than
    0.2 %). The hot files still span 3.0 MB, three times `jal`'s 1 MiB reach.
  - L1I within ±10 % of control on both arms; ITLB within [−30 %, +15 %].
  - Overall I give gate 2 about one chance in four, and gate 3 better than even.

## Addendum 2 (2026-12-10, after rule (a)'s results, before any rule-(b) boot): rule (b), lld's call-graph order

Rule (a) passed the instruction-ratio gate (−0.272 %) and failed the ITLB gate (+5.8 %): RESULTS.md, Addendum 1.

- **Rule (b):** lld `--call-graph-ordering-file` with `--call-graph-profile-sort=cdsort`, on the `-ffunction-sections`
  objects (LFS's and PFS's).
  - The edges come from cgedges.py (this folder), on each control's own twin profile (LP64D's and PLM's step-A
    boots).
  - A call is a direct call linking ra (`jal`, or `jalr ra` / `jalr N(ra)` after its auipc), weighted by its
    executions.
  - An edge naming a function the ELF defines twice is left out.
- **Instrument check before use:** the first draft of cgedges.py missed the `jalr N(ra)` form, 77.5 M executed calls
  on Capstone. A tally of every executed control-transfer shape on both arms found it, and the fixed version gives
  matching call weights: Capstone 165,215,972 in 10,559 edges, Plain 166,465,990 in 10,659 edges.
- **Links:** cglink.sh (not committed: host paths).
  - The same script without the edges reproduces LFS (b0d4f8e9f745deb0) and PFS (19dd91c9049809f2) byte for byte.
  - Capstone's link uses LFS's SDK copy with the two lld options allowed (capstone-cc 9b9a0ca1f0f0893d).
  - LCG `cpugcc_r.full` 614bd10c02c2d69c (edges dddb9a60b58fdeae); PCG `cpugcc_r` 42ff05a80a92e5f3 (edges
    0d0b94f9b3f963c0). No linker warnings on either.
  - Applied: call neighbours sit together (`bitmap_ior_into` and `bitmap_elt_ior` are 0x1a2 B apart on LCG, 0xb0 B
    on PCG; 0x260 B and 0x116 B on FS).
  - Of the 546 hottest functions, 28 on Capstone and 8 on Plain are not in the call graph and keep their default
    place. Capstone's include malloc and stdio, whose libc objects have one `.text` each.
- **Gates:**
  1. Outputs SAME as LP64D / PLM.
  2. **Instruction ratio:** (LCG/LP64D) / (PCG/PLM) − 1 ≤ −0.2 %.
  3. **No Capstone regression against LP64D:** L1I (64 B) at most 6.3358 + 0.015 per 1,000; ITLB at most
     2.9171 + 0.0008.
  4. **Relaxation only, against the FS arm of the same objects:**
     - Capstone: |ΔIN − Δ`auipc`| ≤ 1×10⁻⁵ of LFS's count;
     - Plain: ≤ 1×10⁻⁴ of PFS's count.
  - A pass on all four goes to step C, pre-registered separately.
- **Predictions:**
  - Gates 1 and 4 hold.
  - Capstone instructions fall 0.35-0.45 % against LP64D, and Plain's 0.10-0.20 % against PLM.
  - L1I falls on both arms against FS; ITLB is within [−20 %, +10 %] of LP64D on Capstone.
  - Gate 2 passes (60 %), gate 3 about even, and all four about one in three.

## Addendum 3 (2026-12-10, before any LFC build or boot): rule (b) on the parity compiler (LFC)

**The ask** (runtime lane): the final Full configuration carries LPF, the two parity options
(`-capstone-no-pre-lla`, `-capstone-cap-addr-trunc-free`; capstone-parity-gcc, RESULTS at 4168b5123577). On silicon,
LPF alone reads gcc train01 at 0.9877 of LPC. So rule (b) is worth a board pair only on top of LPF, not against LP64D.

- **LFFS (the FS arm):** perf/cclever/build-arm.sh with LPF's SDK copy (llvm-parity) and LPF's extra flags plus
  `-ffunction-sections`, gcc only.
- **LFC:** LFFS's objects relinked by cglink.sh with rule (b).
  - The edges come from cgedges.py on LPF's own step-A twin profile (mixcen/ic/LPF, the boot counted in
    capstone-parity-gcc) and LPF's `cpugcc_r.full`, by the method of Addendum 2.
  - The link uses LPF's SDK copy with the two lld options allowed, as sdk-cg does for LFS.
  - cglink.sh without the edges must reproduce LFFS byte for byte.
- **Plain arm:** unchanged. PCG against PLM, the Addendum 2 boots; Plain is not built with llvm-parity.
- **Boots:** LFFS, then LFC (run-ic.sh, r7-F gcc footing). Then LFC's three pad images, linked as LCG's were
  (`.text.entry` pads of 1,040, 2,064 and 3,088 B): outputs SAME, IN against LFC's.
- **Gates:**
  1. Outputs SAME as LPF.
  2. **Instruction ratio:** (LFC/LPF) / (PCG/PLM) − 1 ≤ −0.2 %.
  3. **No Capstone regression against LPF:** L1I (64 B) at most 6.0969 + 0.015 per 1,000; ITLB at most
     3.0169 + 0.0008.
  4. **Relaxation only, against LFFS:** |ΔIN − Δ`auipc`| ≤ 1×10⁻⁵ of LFFS's count.
  - A pass on all four makes LFC a board candidate. The pair itself is runtime's to pre-register.
- **Predictions:**
  - Gates 1 and 4 hold.
  - LFC's instructions fall 0.45-0.65 % against LPF. That is LCG's 0.590 % less a share for the 2.42 M calls that
    LPF already removes.
  - Gate 2 passes (55 %). LCG cleared it by 0.04 points, and LPF has fewer calls to relax.
  - ITLB falls 15-30 % against LPF and L1I falls against LFFS, so gate 3 passes (85 %).
  - LFFS is within ±0.05 % of LPF's instructions.
