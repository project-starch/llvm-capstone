# Silicon results for the paper

Consolidated, paper-facing extract of every measurement taken on the CapliFive CVA6
FPGA. The dated notes in `history/` are the investigation trail; **this file is what
a paper author lifts from**. Each entry states the number, the exact conditions, what
it supersedes in the current draft, and what it does **not** establish.

Vehicle: Genesys 2 CVA6, single core, `mcycle`/`minstret` read in-domain throughout (the
unprivileged counters are gated for the domain). **The bitstream is NOT constant across this
file — take it from the entry you are citing, never from this header.**

**⚠ CORRECTED 2026-09-15.** This paragraph previously read *"Vehicle throughout: Genesys 2
CVA6, bitstream `working-caplifive-captype-fixed.bit` (**superseded 2026-08-04** by
`caplifive_fixed_forward.bit`; every number below predates that reflash and must be re-measured
before it is compared with anything taken after)"*. That was accurate for §1–§4c and is false for
most of the file, which matters because a paper author following it would discard or re-measure
results that are current:

* **§4e is dated 2026-08-14** — it already postdates the 2026-08-04 reflash the old paragraph
  treated as the end of the file.
* At least **five** bitstreams appear below, not two: the two named above, then
  `caplifive_s12fix_5097eb166`, `caplifive_r25r26r27_66c4e7517`, and
  `caplifive_r30r31_1bfff7776`.
* Even within §7 the vehicle changes — and several §7 entries are **not silicon at all** (§7g, §7i and
  §7l are emulated / QEMU). Where an entry names its bitstream: §7b–§7d name
  `caplifive_s12fix_5097eb166`; §7e–§7f and §7k name `caplifive_r25r26r27_66c4e7517`; and
  **everything from §7m (2026-09-13) onward — including every Sublet number in §7r–§7y — names
  `caplifive_r30r31_1bfff7776`**. Some entries (§7a, §7h, §7j) name none and state their own
  conditions instead. **Take the vehicle from the entry; do not interpolate across a range** — an
  earlier version of this correction did exactly that and had to be narrowed.
* The last two **do not meet timing**, identically: WNS −12.425 ns, 102,508 of 174,960 failing
  endpoints (§7). §7s bounds what that costs instead of arguing it away — cross-boot reproducibility
  is 0.02–0.05 % on this workload family, far below the differences its ratios rest on.
* The pre-flash numbers were **carried forward by measurement, not by assumption**: §7m re-ran
  §7f–§7k's images unchanged on the flashed bitstream and is the bridge.

Found by the paper lane on 2026-09-15 while checking a draft audit's result table against this
file. The numbers reproduced; the header did not.

Last updated 2026-09-15.

**Benchmark scope is capped by a 4 KiB code window — but the cap is liftable.**
`link-gpfree.ld` forces globals to image offset `0x1000`, so every domain's `.text`
must fit 4096 bytes. That is why the benchmarks are kernel *slices*: `coremark_matrix`
is CoreMark's matrix phase only, deliberately excluding its linked-list phase, and at
~56k cycles it should NOT be called CoreMark without scaling.

The limit is one hardcoded number, not a hardware constraint — the monitor splits at
a **runtime** `code_size` (the whole image size), `gp` is carved from `dom_data`'s
end, and `GPFREE_GLOBALS_OFFSET` appears only in comments. QEMU-validated at 16 KiB
(with a rung having an **initialized** global, exercising the large-RO delivery path)
and at 32 KiB. **SILICON-VALIDATED at 32 KiB as of 2026-09-05** — corrected 2026-09-10; this
line previously read "Not yet silicon-validated" and was overtaken by `board-results/2026-09-05.tsv`,
which carries three passing 32 KiB-window rows (`b2d072e8cbac2b41`, `ffedb2e78f650c94`,
`2fc5b371cc8c7b2a`). Lifting it is what would make full CoreMark
and Dhrystone buildable.

---

## 0. Terms, and how to read every table below

Read this once; every number in this file is one of these.

**The two hardware counters.** RISC-V CPUs expose free-running 64-bit counters. We read
each one immediately before and immediately after the code we care about and subtract,
so every number below is a *delta*, not an absolute.

| term | what it is |
|---|---|
| **cycle** / `mcycle` | Clock ticks elapsed. This is **time** (at a fixed clock, 1 cycle = 1 tick). The thing we ultimately care about. |
| **instret** / `minstret` | **Instr**uctions **ret**ired = how many instructions actually completed. This is **work done**, independent of how fast the machine ran them. |
| **CPI** | **C**ycles **P**er **I**nstruction = `cycles ÷ instret`. How expensive the average instruction was. CPI 1 = one instruction finishes per tick (a perfect pipeline). CPI 2 = each instruction costs two ticks on average — stalls, cache misses, multi-cycle ops. **⚠ CORRECTED 2026-09-10: this CVA6 measures 1.13–6.44 across §4's own table, and two rows ARE near 1.**
The previous wording here said "2.0–3.2, never near 1", and the table it summarises contradicts both
halves: `beebs_aha_mont64` is 1.13 and `ctrsanity` is 1.20, while `beebs_recursion` is 6.44, twice the
old upper bound. Computed straight from the capability column's `cycles / instret` pairs. **The spread
is workload-dependent by a factor of nearly six, so quoting a single CPI range as a property of the
core is the error; quote the row you mean.** This was found when the range was passed to another lane
as an authoritative bound for a runtime estimate — it came from this glossary line rather than from the
data eight lines below it. |

Why both counters matter: cycles alone cannot tell you *why* something is slower. A build
can be slower because it **executes more instructions** (an ABI/codegen cost) or because
**each instruction costs more** (a hardware cost). `instret` separates those two. That
separation is the whole of §3.

**The two builds being compared.** Every overhead number is a ratio of two runs of the
*same source*:

| term | what it is |
|---|---|
| **capability** build | Compiled `-target capstone64` as a pure-capability Capstone **domain** — every pointer is a 128-bit bounded capability. This is the thing being priced. |
| **baseline** build | The identical source, same clang, same `-O`, compiled `-target riscv64` with **no** capability flags. Ordinary RISC-V. This is the denominator. A static gate fails the build if a capability instruction leaks into it. |
| **overhead ratio** | `capability ÷ baseline`. `1.032×` means the capability build cost 3.2% more. Reported separately for cycles and for instructions. |

**Warm vs cold** — applies to the **baseline** only, and it is load-bearing:

| term | what it is |
|---|---|
| **cold pass** | The baseline's *first* run. It pays first-touch **page faults** — the Linux kernel maps each page on first access — *inside* our measurement bracket. |
| **warm pass** | A *second* run of the same code in the same process. Pages are already mapped, so no fault cost. |
| **why warm** | The capability domain has **no paging at all**, so a cold baseline would be charged for something the capability side never pays. Using cold instead of warm gives `beebs_prime` = 0.544×, i.e. "capabilities are 1.8× *faster*" — which is how the confound was caught. **Always warm.** |

So **"warm cycles" / "warm instret"** in §4 just mean: those counters, measured on the
warm (second) baseline pass.

**Other vocabulary used below**

| term | what it is |
|---|---|
| **rung** | One benchmark in the "silicon ladder" — a small kernel (`<name>_kernel.h`) shared verbatim by the capability domain, the baseline, and a native host oracle. |
| **domain** | A Capstone protection context. Entered via `cscall`, left via `csreturn`. |
| **oracle** | The expected answer, computed natively on the host from the identical source. A rung is only counted if the board returns exactly this. |
| **bracket the compute only** | Both counter reads sit *inside* `domain_main`, around the kernel — so domain entry/exit is excluded from both halves and needs no correction. |
| **gp cap-table** | The silicon ABI in use: globals are reached indirectly through a table of capabilities based at `gp` (`ldc rd, i*16(gp)`), rather than by direct address. Source of most of the measured overhead — see §3. |
| **`ldc`** | Load capability (128-bit). The cap-table indirection instruction. |

---

## 1. Primitive costs — cycle-accurate (already in the draft)

Feeds `tab:primcost-rtl`. Method: each operation is an `N`-iteration inner loop
bracketed by two `mcycle` reads with an empty calibration loop subtracted. `cyc/op` =
**cycles per single operation** (the loop total divided by `N`, calibration removed).

**The primitives, in words** — these are the Capstone ISA operations that implement
lending a pointer to another domain and later taking the authority back:

| primitive | what it does | cyc/op |
|---|---|---:|
| `load` | Load through a capability (an ordinary memory read, bounds-checked by hardware). | 2 |
| `shrink` | Narrow a capability's bounds to a sub-range. Pure register op. | 1 |
| `mrev` | **M**int a **rev**ocation node: create a handle that can later invalidate everything derived from this capability. The bookkeeping that makes revocation O(1) later. | 50 |
| `delin` | **Delin**earise: turn a linear (uniquely-owned) capability into a copyable one. | — |
| `revoke` | Invalidate every capability descended from a revocation node. | — |
| `delin` + `revoke` | Measured together. | 121 |
| **`mrev`+`delin`+`revoke`** | **Reclaim** — the full cost of taking authority back after one lend. | **171** |
| **borrow** | reclaim + load — the end-to-end cost of one lend/use/reclaim cycle. | **~173** |

`171` is the number §4's SQLite estimate multiplies by the borrow count.

Super-operation view — the same costs compared against an ordinary unprotected pointer,
to show what the safety actually buys and costs:

| operation | cyc/op | vs raw |
|---|---:|---:|
| raw pointer | 8 | 1.0× |
| **capability borrow** | **182** | **22.8×** |
| copy — 256 B | 902 | 112.8× |
| copy — 1024 B | 3611 | 451.4× |

Growth: **borrow(N) ≈ 75 + 3·(N/2)** cyc/op — base ≈75 cyc, ≈3 cyc per accumulated
revocation node. The temporal cost is the revocation tree (`mrev` + `revoke`);
`delin`, `load` and `shrink` are 1–2 cyc register ops.

Source: `history/21-07-2026_16-12-13_RESULTS-fpga-borrow-cost-cycle-accurate.md`.

---

> ## ✅ RESOLVED 2026-07-28 — measure against the BARE-METAL baseline
>
> The Linux baseline was serving timer interrupts inside the bracket (**I-2**). It is
> replaced by an S-mode OpenSBI payload with **no OS**. Proof it works: the `ctrsanity`
> control, whose clean value is known independently from the domain side, now reads
> **600,041 cyc bare vs 600,309 cyc capability — ratio 1.000** (was 728,727, i.e. 1.21x).
> Quality: **15/15 passes tied at min instret, spread 0** on nearly every rung.
>
> **Every overhead ratio rose. Use the table below; the old numbers are withdrawn.**
> Build: `build-ladder-base-bare.sh`; run: `fpga_driver/run_base_bare_fpga.py`.
> Trail: `history/28-07-2026_02-30-00_RESULTS-bare-metal-baseline-works-*.md`.

## 2. Pervasive spatial safety costs 0 %–111 % in cycles across 15 kernels (bare-metal baseline, current bitstream)

The draft claims spatial safety is pervasive ("every pointer is a bounded
capability, always on"), demonstrates it is **correct**, and never prices it.
This is that price, measured.

> **IN THE PAPER as of 2026-07-27** — `old-parts/evaluation.tex`, new subsection
> `sec:eval-spatial-cost` + `tab:spatialcost` (paper commit `524f5d0`, **local
> only, not pushed** because that repo syncs with Overleaf). §3's ABI-not-hardware
> split is written up in the same subsection, and §4's measured CPI 2.0–3.2 now
> corrects `tab:appoverhead`'s CPI=1 footnote (the SQLite rows are ~2× what this
> hardware would pay; the conservative figures are kept deliberately, since the
> measured CPI comes from these kernels rather than from SQLite).
> **UPDATED 2026-07-28 (rungs 6 and 8).** `tab:spatialcost` now carries `cover` and
> `aha-mont64`, the reading paragraph says **0 %–96 %** rather than 5 %–96 %, and the
> mechanism sentence (*overhead is a property of data access, not execution*) is stated
> in the paper for the first time — it is the strongest claim the table supports and it
> was previously only in this document. The "hardware limitation" paragraph was also
> corrected: it attributed **all** unmeasured kernels to the register-indexed-load
> defect, which R-6 and R-9 refute.
> **When new rungs land, edit `tab:spatialcost` — it is built to take more rows.**

Method: each kernel compiled **twice from the identical source header** by the
**same clang at the same `-O`** — once for `-target capstone64` as a pure-capability
domain, once for `-target riscv64` with no capability flags — and run on the same
board. A static gate fails the build if a capability instruction reaches the
baseline. Baseline is the **warm** pass (the capability domain has no paging). Both
halves bracket the compute only, so domain entry/exit is excluded from both.

The `capability` and `baseline` columns are **cycles**. The two bold columns are the
overhead ratios (capability ÷ baseline) for cycles and for instructions respectively.

### CURRENT — 15 kernels, one bitstream, one compiler, one baseline (2026-09-23)

> **⭐ The layout-randomised table (phase 10, below) supersedes this one for per-kernel numbers:
> medians of 4 layouts with bands. 15 kernels 0.990×–2.154×, median 1.160×, geomean 1.299×.**
>
> **⚠ READ PHASES 8–10 (below) BEFORE QUOTING A SINGLE ROW.** On this silicon, cycle ratios move
> with code layout. The control's 16.7 % was one misaligned loop, and with loops aligned it reads
> 1.000×. The same layout change moves `cover` 0.951× → 1.141× and `janne` +5.4 %. Instruction
> ratios and the table's overall shape are robust; per-kernel cycle ratios are one draw of layout.

**This is the table to cite, with that caveat.** Everything in it comes from `caplifive_m1_054cea69b` (WNS −8.307,
monitor `2dcd3a5`), with each rung built from `ladder-rungs.spec` at its spec `-O` for **both** halves.
The denominators come from the **bare-metal baseline**: one 81 s boot, every row at `15/15` passes
tied at min instret. Every capability value is scored against its native oracle, and every baseline
retval has to match it. Pairing is done by
`tests/rtl-smoke/ladder-revival-2026-09-22/pair-halves.py`, which **refuses** to print a row unless
the control passes three checks: an instruction ratio within 1 % of 1.000, a baseline CPI at the
1.2000 July floor, and a baseline that is a floor (`clean ≥ 10`). All seven of its refusal paths
were negative-tested on perturbed inputs. Fed the retired Linux baseline, it refuses on exactly the
I-2 signature (`clean=1/15`). Where a rung ran in several boots, the table keeps the minimum cycle
count; its instret was identical in every boot, and the largest cross-boot cycle spread was 25
cycles. Raw lines are in the same folder.

| kernel | cap cycles | base cycles | **cycles** | instr | CPI | dominated by | vs 2026-07-28 |
|---|---:|---:|---:|---:|---:|---|---|
| `beebs_cover` | 159,732 | 167,999 | **0.951×** | 0.999 | 0.951 | layout — report as *no measurable overhead* | 0.953× |
| `rv8_primes` | 6,320,385 | 6,286,697 | **1.005×** | 1.000 | 1.005 | neither | July's −O0 row reproduces at 1.290×; −O1 removes the cost |
| `rv8_sha512` | 543,646 | 540,073 | **1.007×** | 0.996 | 1.010 | neither | new |
| `beebs_aha_mont64` | 286,485 | 283,612 | **1.010×** | 1.000 | 1.010 | neither | 1.023× |
| `rv8_sha512s` | 118,603 | 117,035 | **1.013×** | 1.092 | 0.928 | extra instructions, offset by CPI | new |
| `beebs_prime` | 9,684 | 9,283 | **1.043×** | 1.000 | 1.044 | neither | 1.054× |
| `beebs_crc32` | 48,310 | 42,795 | **1.129×** | 0.959 | 1.177 | stalls | new |
| `beebs_ns` | 102,661 | 88,451 | **1.161×** | 0.987 | 1.176 | stalls | new |
| `beebs_cnt` | 114,106 | 94,736 | **1.204×** | 1.197 | 1.006 | extra instructions | 1.353× (capability codegen improved) |
| `beebs_bs` | 2,054 | 1,470 | **1.397×** | 0.992 | 1.409 | stalls | 1.537× (capability codegen improved) |
| `coremark_matrix` | 53,345 | 36,691 | **1.454×** | 1.229 | 1.183 | both | new |
| `matmult_int` | 19,134 | 11,312 | **1.691×** | 1.337 | 1.265 | both | new |
| `beebs_janne` | 593 | 323 | **1.836×** | 0.943 | 1.947 | stalls | new |
| `beebs_recursion` | 19,226 | 9,696 | **1.983×** | 1.500 | 1.322 | both | 1.957× |
| `beebs_insertsort` | 2,518 | 1,193 | **2.111×** | 1.183 | 1.784 | stalls | new |
| *control* `ctrsanity` | 700,268 | 600,041 | **1.167×** | 1.000 | 1.167 | CPI only, identical code | **1.000×** — see below |

**Summary, over the 15 kernels:** 0 %–111 % in cycles, median **1.161×**, geometric mean
**1.285×**. On the six kernels that are comparable like-for-like with July, the geometric mean went
from 1.269× to 1.223×: five fell, and `recursion` rose 1.3 %. **The range widened from 96 % to 111 % because
eight kernels were added, not because any old row got worse.** The new maximum is `insertsort`, a
kernel that could not be measured in July.

**The control does not read 1.000×, and every row above shares its bitstream.** Its 16.7 % is pure
CPI on byte-matched work. It is flat from 500k to 2M instructions and is 1.045× at 5k (next
subsection but one). Two things bound it without explaining it:
- `beebs_aha_mont64` runs half a `ctrsanity` of straight-line compute and reads 1.010×;
- `rv8_primes` runs 3.2 M instructions and reads 1.005×.

So it is not a flat per-instruction silicon tax on capability mode. **Phase 6 narrows it** (subsection "Phase 6 …"). On identical instructions, the control's loop
costs 7 cycles/iteration when its loop starts at `…1ac` and 6 when it starts at `…1a8`, wherever it
sits in the boot (phase 7 ruled out position). **Phase 8 settles it:** one alignment `nop` puts the control at **1.0005×**.
The 16.7 % is loop alignment, and every row's capability cycles may carry the same layout term until
re-measured with aligned loops. Whether some of it hides inside
the stall-dominated rows is **open**. That question is phase 6 of
`ladder-revival-2026-09-22.prereg.md` plus an RTL A/B in simulation; until it is answered, quote the
control's reading beside the table.

**Four rows retire FEWER instructions with capabilities than without, and all four are now
explained.** Each difference reconciles **exactly** to the board's instret, from the disassembly of
the measured capability images and the baseline kernel objects. It was audited adversarially on
2026-09-23. Two of my first-draft attributions did not survive that audit and are corrected here.

| kernel | cap / base instret | what the difference is |
|---|---|---|
| `beebs_crc32` | 29,723 / 31,000 | **Baseline codegen.** The RV64 baseline masks to low bits with a `slli`+`srli` pair; the capability target hoists the mask and uses one `and`. That is +1 per table entry (×256) and +1 per CRC byte (×1024), = 1,280. The capability half has 3 more straight-line instructions: it spills `ra`/`s0` inside its bracket. |
| `beebs_ns` | 61,299 / 62,097 | **Baseline codegen.** The baseline strength-reduces with two induction pointers per loop level, costing +2 per *j*- and *i*-iteration and per repetition, = 774. The rest (24) is straight-line code. (My draft said per *k*-iteration; wrong.) |
| `rv8_sha512` | 460,950 / 462,646 | **A net of per-loop differences** in both directions. Per rep, the capability half is +16 on the chain copy, +48 on w-init, +32 on rounds 0–15 and +8 on the fold, and −128 on rounds 16–79, where the baseline's loop is 96 against 94. That totals −26 × 64 reps. The residual 32 is the baseline's 13-register save/restore, which sits inside its call-wrapped bracket. |
| `beebs_janne` | 198 / 210 | **The measurement bracket, not codegen.** The loops are 190 dynamic instructions on both sides. The capability half inlines the kernel between `volatile` CSR reads, and the compiler moved the pure-arithmetic FNV hash tail *after* the closing read: measured image, `csrr minstret` at `0x70470`, hash from `0x70478`. The baseline brackets an indirect call and counts call, return and the whole tail. Already noted for `janne` in `ctrsanitys_kernel.h`. |

**The bracket asymmetry is a real bias in the instrument. Its sign varies by kernel.** The capability
half brackets inlined code between CSR reads, and the baseline brackets a call. The straight-line
instructions each side counts therefore differ, in a way that depends on the kernel:
- it **understates** capability overhead for `janne`, `ns` and `sha512`;
- it **overstates** it for `crc32` (+3) and for the control (a constant +8 at every length).

For every kernel above ~2k instructions the effect is well below 1 %. For `janne` (~200 instructions)
it is ~6 % of the instruction count, and **it favours the capability half**. The same holds to first
order for cycles, since the baseline's cycle window wraps its instret window. The cycle bias is **not
quantified**: that needs a capability-half *null* rung to pair with the baseline's
`null: cycles=16 instret=7`, and none exists. It cannot explain `janne`'s cycle ratio: 593 vs 323 is
+270 cycles on 12 *fewer* instructions. So `janne`'s 1.836× is a real cost, measured by an instrument
that slightly understates it.

**Summary for citing:** none of the four sub-1.0 instruction ratios is a capability effect. Two are
the RISC-V backend emitting slightly worse baseline code (`crc32`, `ns`). One is a net of small
per-loop differences (`sha512`). One is the bracket (`janne`). Their costs are carried by their CPI
ratios.

**A claim this table now puts under pressure.** "Capability overhead is a property of DATA ACCESS,
not of execution" (below) rested on `cover` and `mont64`, which touch no data and cost nothing.
`rv8_sha512` does array work through globals in every one of its 80 rounds: four indexed loads from
the 16-word rolling window `sha_w[16]`, a store back into it, and one read of `sha512_k[80]`
(`silicon-ladder/rv8_sha512_kernel.h:98-106`). It also costs nothing (1.007×). The
sentence may still hold in some narrower form, such as *irregular* or *pointer-chased* access, but
that narrowing is the lead's to make, not this table's. It is flagged here and not rewritten.

**The paper's `tab:spatialcost` is now stale.** It carries the July rows, including `rv8_primes`
1.263× at −O0. Edits to the paper are ask-first; this subsection is the source for them.

### HISTORICAL — uniform −O1, bare-metal baseline, one harness, one session (2026-07-28)

> **Superseded by CURRENT above.** It was taken on a July bitstream with a July compiler. Keep it for
> the record and for the vs-July column; do not cite it beside the current table.

| benchmark | opt | capability | baseline | **cycles** | **instr** | **CPI ratio** |
|---|---|---:|---:|---:|---:|---:|
| `beebs_prime` (pure scalar) | −O1 | 9,782 / 2,708 | 9,283 / 2,704 | **1.054×** | 1.001× | 1.052 |
| `rv8_primes` (sieve) | −O0 [*] | 17,283,292 / 8,773,753 | 13,679,903 / 7,764,899 | **1.263×** | 1.130× | 1.118 |
| `beebs_cnt` (matrix seed+sum) | −O1 | 128,175 / 76,429 | 94,736 / 57,949 | **1.353×** | 1.319× | 1.026 |
| `beebs_bs` (binary search) | −O1 | 2,259 / 875 | 1,470 / 827 | **1.537×** | 1.058× | 1.452 |
| `beebs_recursion` (deep+mutual) | −O1 | 18,971 / 2,944 | 9,696 / 2,019 | **1.957×** | 1.458× | 1.342 |
| **`beebs_cover`** (switch coverage, control-flow only) | −O1 | 159,952 / 76,471 | 167,778 / 76,513 | **0.953×** ⚠ | **0.999×** | 0.954 |
| **`beebs_aha_mont64`** (Montgomery modmul, no arrays) | −O1 | 290,071 / 256,699 | 283,612 / 256,622 | **1.023×** | **1.000×** | 1.023 |
| **`ctrsanity`** (**control**: identical code both sides) | −O1 | 600,309 / 500,033 | 600,041 / 500,022 | **1.000×** | 1.000× | 1.000 |

Cells are `cycles / instret`. **Pervasive spatial safety costs 0 %–96 % in cycles**,
depending entirely on kernel shape.

⚠ **`beebs_cover` reads 0.953×, i.e. nominally *faster*. Do NOT report it as a speedup.**
The instruction ratio is **0.999×** — both builds retire the same work (76,471 vs 76,513,
42 apart out of 76,000) — so there is no mechanism by which capabilities could make this
kernel faster. The 4.7 % cycle difference is code layout/alignment, and layout sensitivity
is documented here (2026-07-26: four added instructions flipped a passing rung). **Report it
as "no measurable overhead", not a negative cost.**

**Re-measured 2026-07-28 under the corrected ABI, and the row survives.** It was first
taken while GlobalMerge was packing this rung's 3 globals into one `.L_MergedGlobals`
container -- i.e. one union-bounds capability, not the per-object bounds the paper
claims. GlobalMerge is now disabled under gp-captable (an ABI invariant, not a tuning
knob) and the rung was re-run on the board: **290,071 cycles** against the previous
289,869, with instret byte-identical at 256,699. A 0.07 % cycle difference, so the
conclusion is unchanged -- but it is now measured in the configuration the paper
describes rather than a weaker one.

**`beebs_aha_mont64` is the independent confirmation `cover` needed** (added 2026-07-28).
It retires **256,699 vs 256,622** instructions — **77 apart out of 256,000, a ratio of
1.0003×** — for 1.023× the cycles. Its value is that it reaches the same place as `cover`
by a completely different route: `cover` is control-flow (180 switch dispatches, no data),
`mont64` is straight-line 64-bit arithmetic (a 64-iteration shift-and-subtract modulus, a
64-iteration binary GCD, 64×64→128 multiplies) with 24 B of scalar globals and no array of
any kind. Two unrelated execution profiles, both landing at a **1.000× instruction ratio**.
One rung at ~1.00× invites the reading that it was a lucky kernel; two, sharing only the
property of not touching data, make it the mechanism.

It also cleanly separates *cost* from *work*: mont64 is the second-longest rung in the
table by instructions (256 k, behind only `ctrsanity` and `rv8_primes`), so the ~0 %
overhead is not an artefact of a short run.

**It is the most informative row, not merely the sixth.** `cover` is control-flow dominated
— 180 switch dispatches per call, one global, essentially no data traffic — and its 0.999×
instruction ratio says the gp-captable ABI adds **nothing** when a kernel does not touch
data. Beside `cnt` (+31.9 % instructions, bulk array work) and `bs` (+44.6 % CPI,
dependency-chained loads), the table now separates the cost cleanly: **capability overhead
is a property of DATA ACCESS, not of execution.**

[*] ~~**`rv8_primes` HANGS at −O1 on this silicon** and is measurable only at −O0~~ — **STALE,
corrected 2026-09-23.** Its blocker **C-3** has read `GONE` since **2026-09-05**
(`ISSUES-ARCHIVE.md:1801`, `rv8_primes` returning oracle 99991 at −O2 on silicon), and this footnote
never followed. Re-measured at −O1 on `caplifive_m1_054cea69b` it returns its oracle and reads
**1.005× cycles at a 1.000 instruction ratio**, against the 1.263× below taken at −O0 with a 1.130
instruction ratio.

**What that does and does not establish.** At −O1, on this bitstream, `rv8_primes` carries **no
measurable capability overhead**. It does **not** establish that the published 1.263× was "an
optimisation-level artefact": the two figures differ in **two** variables, the −O level *and* the
bitstream/compiler, and **no −O0 measurement exists on current silicon**. An earlier version of this
note made that attribution anyway; it is withdrawn as unearned. The −O0 row is retained below as its
own row rather than explained away. (Its −O0 pair is internally consistent, so that ratio is valid;
only cross-row `-O` comparison is affected.)

**SETTLED 2026-09-23 (phase 5) — the attribution is now EARNED, by a measurement where only the −O
level varies.** Both halves were rebuilt at `LADDER_OPT=-O0` and run on `caplifive_m1_054cea69b`
(`ladder-revival-2026-09-22/phase5-rv8primes-O0.result-lines.txt`). Every pre-registered prediction
held:

| `rv8_primes` | capability | baseline | cycles | instr |
|---|---:|---:|---:|---:|
| −O0, July bitstream (published) | 17,283,292 / 8,773,753 | 13,679,903 / 7,764,899 | 1.263× | 1.1299 |
| **−O0, this bitstream** | 17,876,546 / **8,773,753** | 13,861,379 / **7,764,899** | **1.290×** | **1.1299** |
| −O1, this bitstream | 6,320,385 / 3,245,855 | 6,286,697 / 3,245,861 | 1.005× | 1.000 |

- **Both halves retire exactly July's instruction counts at −O0.** The codegen has not moved, so the
  cycle shift is the silicon's.
- **The −O0 row reproduces:** 1.290× against 1.263× is +2.1 %, inside the pre-registered ±3 %.
  The refutation (≈ 1.00×) did not fire.
- So on one bitstream, **`rv8_primes` costs 1.290× at −O0 and 1.005× at −O1.** The overhead in
  the published row is a −O0 codegen cost: 13 % more instructions, which the −O1 build removes.
- The small silicon drift is capability-side-weighted: capability CPI +3.4 % since July, baseline
  +1.3 %. That is the same direction as the control's capability-only rise, and much smaller. It is
  recorded, not explained.
- At −O0 `ctrsanity` is **not** a matched control (instruction ratio 1.333, because the capability
  target emits more at −O0). As pre-registered it served only as the oracle and floor check (correct,
  15/15, spread 0), and its ratio is not quoted.

### ⚠ SUPERSEDED 2026-09-22 — all eight of these rungs now MEASURE on `caplifive_m1_054cea69b`

The table below is a 2026-07-28 coverage bound and its blocker is retired. Re-run on the current
bitstream, **all eight return their correct native oracle** — including the three whose entries name
R-6, R-7 and R-9 rather than R-1. R-1's own probes (`rawhazard5/6/7`) read the reference model on
every live slot. Evidence and method:
`tests/rtl-smoke/ladder-revival-2026-09-22/` (pre-registration committed before the first boot).

**These rows are RE-MEASURED on the current bitstream, and the earlier reason for withholding them is
withdrawn.** An earlier version of this note reported a control discrepancy of 7.8 %, then 1.8 %, and
blamed the baseline vehicle. Those were measured with the **retired** baseline
(`run_ladder_base_fpga.py`), whose limitation is `ISSUES-ARCHIVE.md:4221` — *"I-2 — Linux baseline
served interrupts inside the bracket `FIXED` … Fixed 2026-07-28 by removing the OS"* — with the exact
`1/15 passes tied at min instret` signature observed. This table names its own instrument in its
heading: **bare-metal baseline**. Both figures and their mechanisms are withdrawn.

On the correct instrument the denominators **reproduce this table to the digit** — `ctrsanity`
600,041/500,022, `beebs_prime` 9,283/2,704, `rv8_sha512` 540,073/462,646 — at `15/15 passes at min
instret, spread 0`, two months and several bitstreams later.

### All eight rows, re-measured (2026-09-23, `caplifive_m1_054cea69b`)

| rung | published | re-measured | shift | instr ratio then → now |
|---|---:|---:|---:|---|
| `beebs_cover` | 0.953× | 0.951× | −0.3 % | 0.999 → 0.999 |
| **`ctrsanity`** | 1.000× | **1.167×** | **+16.7 %** | 1.000 → 1.000 |
| `beebs_aha_mont64` | 1.023× | 1.010× | −1.2 % | 1.000 → 1.000 |
| `beebs_prime` | 1.054× | 1.043× | −1.0 % | 1.001 → 1.000 |
| `rv8_primes` | 1.263× (−O0) | 1.290× at −O0 / 1.005× at −O1 | −O0: +2.1 % | 1.130 → 1.130 (−O0) |
| `beebs_cnt` | 1.353× | 1.204× | −11.0 % | 1.319 → 1.197 |
| `beebs_bs` | 1.537× | 1.397× | −9.1 % | 1.058 → 0.992 |
| `beebs_recursion` | 1.957× | 1.983× | +1.3 % | 1.458 → 1.500 |

**Four rows reproduce within ±1.3 %.** Two moved, and the paired halves say which side moved: in
both cases the **baseline is byte-for-byte the July measurement** and the **capability half got
cheaper**.

| rung | baseline instret | baseline cycles | capability instret |
|---|---|---|---|
| `beebs_cnt` | 57,949 → 57,949 (unchanged) | 94,736 → 94,736 (unchanged) | 76,429 → 69,387 (**−9.2 %**) |
| `beebs_bs` | 827 → 827 (unchanged) | 1,470 → 1,470 (unchanged) | 875 → 820 (**−6.3 %**) |

A falling instruction *ratio* on its own is equally consistent with the baseline getting worse; the
unchanged denominators above are what rule that out and make this an attribution rather than an
assertion. **Capability codegen improved on these two kernels and the cycle ratio followed.**

`rv8_primes` reproduces at −O0 (1.263× → 1.290×, identical instruction counts on both halves), and
its −O1 cost is 1.005× on the same silicon. See the SETTLED block above.

**Six rows reproducing or explaining themselves is a stronger certification of the pairing than a
single control rung**, which matters because the control is the one row that does not.

### `ctrsanity`'s +16.7 % is a SATURATING CPI step, and it is that kernel's, not this silicon's

> **Heading SUPERSEDED by phase 6 below.** The step is not a length effect. The one fast rung differs
> from the slow ones in its hot loop's start address (`…1a8` vs `…1ac`, identical instructions) **and**
> in always running first in the boot at VA `0x10000`. Phase 7 ruled out position, so this is a layout
> sensitivity of this silicon rather than a property of the kernel. "Saturating" was a fixed
> ~250-cycle term being diluted. The table below is still correct as data.

Its instruction ratio is 1.000 in both vintages and its baseline is byte-identical to July, so the
capability half alone moved: **600,309 → 700,268 cycles for the same work.** The same kernel at three
lengths, all in one boot (`ladder-revival-2026-09-22/phase4-control-length-series.result-lines.txt`):

| length (instr) | cycle ratio | capability CPI | baseline CPI |
|---:|---:|---:|---:|
| 5,029 | 1.0457 | 1.2557 | 1.2027 |
| 500,030 | **1.1670** | 1.4005 | 1.2000 |
| 2,000,030 | **1.1668** | 1.4001 | 1.2000 |

**The ratio is flat by 500k.** 500k → 2M moves it by **−0.02 %** across a 4× increase in work,
while the baseline CPI sits at exactly 1.2000 throughout — so the denominator contributes nothing
and the whole of the rise is capability-side.

**Two regimes are measured; the transition between them is NOT.** Capability CPI reads 1.256 at 5k
and 1.400 at both 500k and 2M. Nothing was sampled between 5k and 500k — a 100× gap — so these
three points cannot distinguish a smooth ramp from a step at 50k from a bump-and-settle. Read them
as *at 5k the overhead is 1.046×; by 500k it is 1.167× and unchanged at four times that length*.
**Do not read a curve off this table.** One rung at `CTRSANITY_N = 10000` (~50 k instructions) would
give the shape; until it is run, the climb is undescribed.

That it is *this kernel's* property and not the bitstream's is what the eight rows above establish:
`beebs_aha_mont64` runs 256,697 instructions — half a `ctrsanity` — and reads 1.010×.

**What this does NOT say.** Nothing here explains the step. Three points characterise its shape and
its saturation; they do not identify a mechanism, and the pre-registration forbade offering one
afterwards from these points alone. **Quote the rows above; do not quote a cause.**

### Phases 6–8 (2026-09-23): the control's 16.7 % is a loop-alignment artifact (aligned, it reads 1.0005×)

Six lengths were run in one boot per half (`ladder-revival-2026-09-22/phase6-control-length-series.result-lines.txt`).
The run is valid: every baseline CPI is 1.2000–1.2029, and the three lengths measured before
reproduce to within 0.016 %.

| length | cycle ratio | capability cycles − 1.4 × instret | capability loop starts at |
|---:|---:|---:|---|
| 5,029 | 1.0449 | −730 (runs at **1.2** CPI + 276) | `0x101a8` (8-byte aligned) |
| 20,030 | **1.1768** | 249 | `0x201ac` |
| 100,030 | 1.1687 | 249 | `0x301ac` |
| 250,030 | 1.1675 | 251 | `0x401ac` |
| 500,030 | 1.1671 | 270 | `0x501ac` |
| 2,000,030 | 1.1668 | 270 | `0x601ac` |

**The pre-registered onset model is REFUTED.** It predicted 1.1365 at 20k; the board read 1.1768, a
miss of +0.040, and 100k also misses (+0.0078). A "first ~3.7k instructions free" prefix does not
exist: at 20k **every** iteration pays. The other pre-registered labels do not describe the data
either. 20k exceeds 1.172 (the "bump" threshold), but only because a fixed ~250 cycles is diluted less
at short length; it is not a transient.

**What the data do show exactly:**
- **At every length ≥ 20k,** capability cycles = **1.4000 × instret + ~250**. That is **7 cycles per
  5-instruction iteration**, against the baseline's 6, on byte-matched work.
- **At 5k** the capability loop runs at the baseline's **6 cycles per iteration**.
- **The boundary is a property of the binary, not of elapsed time.** `CTRSANITY_N` is a compile-time
  constant: 1000 fits a 12-bit `li`, while 4000 and above need `lui`+`addiw`. That one extra
  instruction moves the otherwise **instruction-identical** 20-byte loop (`srai/xor/addi/add/bne`,
  registers renamed) from `…1a8` to `…1ac`.

**And a confound.** The one fast rung, `ctrsanitys`, has also been **first in the boot** in every
run so far. So it is always at entry VA `0x10000`, and every slow rung sits at `0x20000` or above.
"Loop starts 8-byte aligned" and "first rung / lowest VA" are perfectly confounded in this data. It
has **not** been shown that the 16.7 % tracks loop alignment rather than position; the two
explanations are tied.

**What this does NOT establish:**
- **A mechanism.** Fetch-block counting does not separate the two addresses.
- **That alignment alone is the variable.** Nearby code differs too: `blez a3` vs `blez a4`.
- **Why the baseline does not show it.** Its RVC-compressed 14-byte loop runs at 6 cycles/iteration at
  `…200`, `…294` and `…2de` alike.

**Consequence for the CURRENT table, stated as a risk and not a correction:**
- Every capability-half cycle count may carry a layout term of up to one cycle per hot-loop iteration,
  depending on where its loop happens to land.
- The July control reading 1.000× is consistent with its loop having landed aligned. This was not
  checked; that image is gone.
- It also fits the 2026-07-26 finding that four added instructions flipped a rung, and `cover`'s
  0.951×.
- Until the pair below is run, read per-kernel differences of a few percent as within layout noise.

**Next, phase 7 (to be pre-registered before it runs):** break the confound with a 2×2. Two
variables, each changed alone:
- **alignment:** the same kernel and N built with the loop at `…1a8` and at `…1ac`, e.g. by
  loop-alignment padding in one build only;
- **position:** each built image placed both first and not-first in the boot.

If the aligned build is fast wherever it sits, it is alignment; if whichever rung is first is fast, it
is position. After that, run both images in RTL simulation (E2b, same RTL). The simulation trace, not
these points, is where a mechanism can come from.

**PHASE 7 RESULT (2026-09-23): boot position is RULED OUT.** The rungs were reordered, with no
rebuild (`phase7-alignment-vs-position.result-lines.txt`): `ctrsanity20k` ran **first** at `0x10000`
with its loop at `0x101ac`, and `ctrsanitys` ran **second** with its loop at `0x201a8`. Neither
moved:

| | first in boot | not first |
|---|---|---|
| loop at `…1a8` | fast (phase 6) | **fast (phase 7)**: 1.2 × instret + 248 |
| loop at `…1ac` | **slow (phase 7)**: 1.4 × instret + 270 | slow (phase 6) |

The reproduction control `ctrsanity` read 700,316 against 700,312. The pre-registered rule "neither
moves ⇒ alignment" applies.

**What that licenses, precisely:**
- The 16.7 % tracks the hot loop's start address (`…1a8` vs `…1ac`), not its position in the boot.
- The fast and slow builds still differ by one more thing: the extra `lui` ahead of the loop (and
  `blez a3`/`a4`). A **same-N pair differing only in loop padding** is the clean final test of
  alignment.
- The mechanism still has to come from the RTL simulation trace of the two images (E2b).
- Until then, "loop alignment" is the best-supported description, not an explanation.

**PHASE 8 RESULT (2026-09-23): the control's 16.7 % is a LOOP-ALIGNMENT artifact.** The capability
half was rebuilt with `-falign-loops=8`. Against the plain images measured in phase 7, the only change
in `domain_main` is one `nop`, executed once, which moves the loop from `…1ac` to `…1b0`
(`phase8-aligned-loop-pair.result-lines.txt`):

| rung | loop at `…1ac` (plain) | loop at `…1b0` (+1 `nop`) | pre-registered |
|---|---:|---:|---:|
| **`ctrsanity` (control)** | 1.1671× | **1.0005×** (600,336 / 600,042) | ~1.000 |
| `ctrsanity20k` | 1.1777× | **1.0113×** | ~1.010 |
| `ctrsanitys` (loop at `…1a8`, unchanged) | 1.0402× | 1.0409× | unchanged |

- **The run is valid.** Instret rose by exactly 1 (the `nop`), the `nop` is present in the images
  that ran, the in-boot control moved 0.06 %, and every oracle is correct.
- **The finding.** On this silicon, the control's 5-instruction loop costs **one extra cycle per
  iteration when it starts at 4 mod 8**. Aligned, the control reads **1.000×, as it did in July**.
  The CPI "rise" since July was the loop landing misaligned in today's build, not a capability cost
  and not a silicon regression in the ordinary sense.
- **What remains open.**
  - The mechanism: E2b simulates the two `ctrsanity20k` images; a fetch/realign bubble on a
    misaligned taken-branch target is the obvious candidate, **not yet shown**.
  - Why the baseline's compressed loop is insensitive at three offsets.

**CONSEQUENCE FOR THE CURRENT TABLE, and it is not small.** Every row's capability cycles include
whatever this penalty its hot loops happened to incur, and loop placement is effectively random per
build. A kernel whose hot loop landed at 4 mod 8 may carry one cycle per iteration of pure layout
cost. The relative size of that cost is 1/(cycles per iteration), so it is larger for tighter loops:
16.7 % for the control's 6-cycle loop. The baseline half's compressed loop was insensitive at three
offsets, but that is **one loop**, so the sign of the net effect on other rows is not established
either. It is most likely an overstatement of capability overhead, but not shown to be. **The per-kernel numbers above are
therefore not yet separable from layout.** The fix is a re-measurement with loops aligned in BOTH
halves (phase 9). Whether the paper then quotes the aligned table, the default one, or both is the
lead's call; this subsection only establishes that the difference exists.

**PHASE 9 RESULT (2026-09-23): aligning loops fixes the CONTROL but does NOT stabilise the table.
Layout sensitivity is broader than loop entry, and it affects BOTH halves.** All 15 kernels and both
controls were re-measured with `-falign-loops=8` in both halves
(`phase9-aligned-full-table.result-lines.txt`). The run is valid:
- the pairing gate passed and the control reads **1.0004×**, so pre-registered prediction 1 held;
- all 17 baselines are 15/15, every oracle is correct, and the bitstream and flags are confirmed.

| kernel | default layout (CURRENT) | loops aligned, both halves | shift |
|---|---:|---:|---:|
| `rv8_sha512` | 1.007× | 1.006× | −0.1 % |
| `rv8_primes` | 1.005× | 1.007× | +0.2 % |
| `rv8_sha512s` | 1.013× | 1.014× | +0.1 % |
| `beebs_aha_mont64` | 1.010× | 1.015× | +0.5 % |
| `beebs_prime` | 1.043× | 1.050× | +0.7 % |
| `beebs_crc32` | 1.129× | 1.122× | −0.6 % |
| `beebs_ns` | 1.161× | 1.139× | −1.9 % |
| **`beebs_cover`** | **0.951×** | **1.141×** | **+20.0 %** (capability +12.2 %, baseline −6.5 %) |
| `beebs_cnt` | 1.204× | 1.200× | −0.4 % |
| `beebs_bs` | 1.397× | 1.439× | **+3.0 %** |
| `coremark_matrix` | 1.454× | 1.460× | +0.4 % |
| `matmult_int` | 1.691× | 1.683× | −0.5 % |
| `beebs_janne` | 1.836× | 1.936× | **+5.4 %** |
| `beebs_recursion` | 1.983× | 1.957× | −1.3 % |
| `beebs_insertsort` | 2.111× | 2.069× | −2.0 % |
| geometric mean | 1.285× | 1.303× | |

**How the pre-registered predictions scored:**
- **Prediction 2 ("no row rises > 2 %") is REFUTED for three rows:** `cover`, `janne` and `bs`.
- **The expectation that rows would fall was wrong:** 12 of 15 move by less than ±2 %.
- `-falign-loops=8` is not a layout neutraliser. It pads every loop, which moves all the code after
  each pad, and in some kernels that moves branch targets or other hot code into a worse position.
- Instruction counts barely move (`cover` 76,469 → 76,501), so the swings are cycles, i.e. layout.
- `cover` is the extreme case. It is 180 switch dispatches per call with jump tables disabled, so it
  is branch-dense. Its **baseline** moved 6.5 % under the same flag, so the "baseline is layout-
  insensitive" hint from phase 6 does not generalise.

**What this means for citing the table:**
1. **Robust to layout:** the range's shape. Several kernels at ~1.00–1.05×, several at 1.1–1.5×, and
   `janne`/`recursion`/`insertsort` near 2×. The instruction ratios are robust too, because they are
   layout-independent.
2. **Not robust:** any single kernel's cycle ratio to better than a few percent. For branch-dense
   kernels it is not robust to better than ~20 %. `cover`'s "0.951×, report as no measurable
   overhead" and its "1.141×" are both one draw of layout.
3. **The honest measurement is a layout-RANDOMISED one.** For each kernel, build K layouts (e.g. a
   variable pad ahead of the kernel in both halves) and report the median and the band. That is the
   standard remedy for this well-known class of measurement bias, and it is a methods decision for the
   lead before the paper quotes per-kernel cycle ratios.

### LAYOUT-RANDOMISED TABLE, phase 10 (2026-09-23): 15 kernels × 4 layouts, both halves

The lead chose the layout-randomised measurement.
- **The knob.** `-DLADDER_PAD=K` emits a file-scope `.p2align 6` + K four-byte `nop`s at the top of
  each rung's translation unit, in both halves. It shifts every function in that object by 4K bytes,
  helpers included, and executes nothing.
- **The run.** K = 0..3, each a full capability boot plus a full bare-metal sweep of 17 rungs (two
  controls + 15 kernels), at spec `-O` (`phase10-layout-randomised.result-lines.txt`).
- **Validity.** Checked at every K:
  - the gate passed (control instruction ratio 1.00002, baseline CPI 1.2000, 15/15);
  - all 68 baselines are 15/15, every oracle is correct, and all 8 sessions ran on
    `caplifive_m1_054cea69b` with the matching flags.

| kernel | K=0 | K=1 | K=2 | K=3 | **median** | band (min–max) | spread | instr |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `beebs_cover` | 0.984 | 0.991 | 0.994 | 0.990 | **0.990×** | 0.984–0.994 | 1.0 % | 0.999 |
| `rv8_sha512` | 1.006 | 1.007 | 1.006 | 1.007 | **1.006×** | 1.006–1.007 | 0.1 % | 0.996 |
| `rv8_primes` | 1.010 | 1.007 | 1.008 | 1.008 | **1.008×** | 1.007–1.010 | 0.3 % | 1.000 |
| `beebs_aha_mont64` | 1.010 | 1.010 | 1.010 | 1.011 | **1.010×** | 1.010–1.011 | 0.1 % | 1.000 |
| `rv8_sha512s` | 1.014 | 1.014 | 1.015 | 1.014 | **1.014×** | 1.014–1.015 | 0.1 % | 1.092 |
| `beebs_prime` | 1.046 | 1.047 | 1.049 | 1.052 | **1.048×** | 1.046–1.052 | 0.6 % | 1.000 |
| `beebs_crc32` | 1.129 | 1.127 | 1.129 | 1.129 | **1.129×** | 1.127–1.129 | 0.2 % | 0.959 |
| `beebs_ns` | 1.160 | 1.160 | 1.162 | 1.161 | **1.160×** | 1.160–1.162 | 0.2 % | 0.987 |
| `beebs_cnt` | 1.200 | 1.200 | 1.200 | 1.200 | **1.200×** | 1.200–1.200 | 0.0 % | 1.197 |
| `beebs_bs` | 1.456 | 1.468 | 1.422 | 1.377 | **1.439×** | 1.377–1.468 | **6.6 %** | 0.992 |
| `coremark_matrix` | 1.462 | 1.460 | 1.458 | 1.459 | **1.460×** | 1.458–1.462 | 0.3 % | 1.229 |
| `matmult_int` | 1.691 | 1.684 | 1.689 | 1.687 | **1.688×** | 1.684–1.691 | 0.4 % | 1.337 |
| `beebs_recursion` | 1.980 | 1.955 | 1.964 | 1.979 | **1.972×** | 1.955–1.980 | 1.3 % | 1.500 |
| `beebs_janne` | 1.994 | 1.906 | 2.031 | 1.991 | **1.993×** | 1.906–2.031 | **6.6 %** | 0.943 |
| `beebs_insertsort` | 2.160 | 2.139 | 2.147 | 2.185 | **2.154×** | 2.139–2.185 | **2.2 %** | 1.183 |
| *control* `ctrsanity` | 1.167 | 1.000 | 1.000 | 1.000 | 1.000× | 1.000–1.167 | 16.7 % | 1.000 |
| *control* `ctrsanitys` | 1.045 | 1.210 | 1.037 | 1.048 | 1.046× | 1.037–1.210 | 16.7 % | 1.002 |

**Over the 15 kernels' medians:** 0 %–115 % (0.990×–2.154×), median **1.160×**, geometric mean
**1.299×**.

**What this establishes:**
1. **12 of 15 kernels are layout-stable to within ±1.3 %.** Their CURRENT numbers were already good
   to that precision. Instruction ratios do not move at all across layouts, as expected.
2. **Three kernels carry a real layout band.** `bs` and `janne` each spread 6.6 %, `insertsort`
   2.2 %. These three are the shortest-running kernels in the table, so a handful of cycles is a
   visible fraction. Quote them with their band.
3. **`cover` is ≈ 0.99× in all four layouts.** "No measurable overhead" is supported again, now as
   a band rather than one draw. Its phase-9 reading of 1.141× came from what `-falign-loops=8` did
   to it, not from layout in general.
4. **Pre-registered prediction 3 is REFUTED.** It said a loop starting at 4 mod 8 costs a cycle per
   iteration, so `ctrsanity` would be slow at K=0 and K=2.
   - At K=2 its loop sits at `…1b4` (4 mod 8) and it is **fast**.
   - What the two control kernels share is narrower: across `…1a8 / …1ac / …1b0 / …1b4 / …1b8`,
     **only `…1ac` is slow**. `ctrsanitys` turns slow (1.210×) exactly at K=1, when its loop moves
     to `…1ac`.
   - For that loop the backward `bne` then sits in the **last 4 bytes of a 16-byte block**
     (`…1bc`), and so does the loop's end at a 64-byte boundary. Several candidate mechanisms fit.
     **None is claimed.** This is the specific pair E2b must simulate: `…1ac` against `…1b4`.

     **E2b, RTL simulation (2026-09-24): REPRODUCED, and it is not a capability effect.** The board
     loop (same five 4-byte instructions, 4000 iterations) was placed at the five board offsets
     within a 64-byte line and timed by `mcycle` on the RTL of this bitstream (`capstone-ariane
     054cea69b`, Verilator, `--sv_seed 1`; `ladder-revival-2026-09-22/sim-loopalign.result-lines.txt`,
     test `sim-loopalign-ctrsanity.S`). Offset **44 (`…1ac`) runs 7.009 cycles/iteration; offsets 40,
     48, 52, 56 run 6.008–6.009** -- the board's 7-vs-6 split, cycle for cycle, and **identically in
     plain M-mode and after `capenter`**, so it is a property of the core's front end on 4-byte code,
     not of capability execution.

     **MECHANISM, established 2026-09-24 by waveform + a discriminating run + the RTL source.**
     - **The unit is the 16-byte I-cache line, NOT 64 bytes.** This target's I-cache line is 128
       bits (`capstone_cv64a6_imafdc_sv39_config_pkg.sv:46`, `CVA6ConfigIcacheLineWidth = 128`) and
       fetch is 4 bytes/cycle. An earlier version of this paragraph said "last word of the 64-byte
       line (and of its 16-byte fetch block)"; the 64 was the test's sweep window, and the fetch
       width is 4 bytes. Corrected here.
     - **What happens.** Each cycle the front end fetches PC+4 speculatively. When the loop's taken
       backward `bne` occupies the **last word of its 16-byte line** (address mod 16 = 12), that
       PC+4 fetch lands in the NEXT line, which a 20-byte loop never executes. So it misses. The
       predicted-taken redirect asserts `kill_s2` (`frontend.sv:345`: `kill_s2 = kill_s1 |
       bp_valid`), and the I-cache FSM's miss path, when killed, drops to `IDLE` **without
       issuing the refill** (`cva6_icache.sv:294-295`; `mem_data_req_o` at `:301` is never
       reached).
       - The redirect is then accepted a cycle late, which is the **+1 cycle/iteration**.
       - Because the refill is abandoned, **the line is never installed and the miss recurs on
         every iteration**.
       - On the hit path the killed fetch still lets the FSM accept the redirect in the same cycle
         (`:275-286`), so there is no bubble.
     - **Waveform** (`sim-loopalign-wave.S`): at offset 44 the fall-through fetch at `0x80000080`
       shows `cl_hit=0000`, `kill_s2=1` and the FSM READ→IDLE every iteration (period 7 cycles). At
       offset 52 the fall-through at `0x80000108` shows `cl_hit=0001` and the FSM stays in READ
       (period 6).
     - **Discriminator** (`sim-loopalign-warm.S`): executing the line after the loop ONCE before
       it removes the penalty, 7.453 → **6.453** cycles/iteration against the fast control's 6.406.
     - **It predicts all five board offsets by position mod 16.** The branch sits 16 bytes after
       the loop start, so it has the start's phase: `…1a8`→8, `…1ac`→**12**, `…1b0`→0, `…1b4`→4,
       `…1b8`→8. Only `…1ac` is slow.

     **For the paper and for the hardware side:**
     - **The control's 16.7 %** is a front-end performance defect of this core: a speculatively
       fetched I-cache miss that a taken-branch redirect kills is never refilled. It is not a
       capability cost. Any loop whose taken backward branch falls in the last word of a 16-byte
       line pays one cycle per iteration, in either half of the ladder.
     - **This is also the mechanism behind the ladder's layout bands (phase 10)**, and it is what
       `-falign-loops` and the layout pad move in and out of.
     - **Worth handing to the RTL owner**, since refilling (or not killing) a demand miss that is
       already on the right path would remove it. That is a design change, not ours.
5. **Pre-registered prediction 2 (K=0 reproduces CURRENT within 0.5 %) rested on a premise that held
   for only 11 of 17 rungs.**
   - The premise was checked at the desk on one rung. For 6 rungs the TU's `.text` does not start
     64-byte aligned by default, so `.p2align 6` moves their code even at K=0.
   - Among the 11 code-identical rungs, 9 reproduce within 0.5 %.
   - `janne` (+7.3 %, 636 vs 593 cycles) and `insertsort` (+3.2 %) do not, on identical code. That
     is boot-to-boot or entry-VA variation. `janne` has now read 593 / 603 / 636 in three boots.
   - So sub-few-thousand-cycle kernels vary by a few percent across boots **as well as** across
     layouts. Their bands above understate that, because each layout is one boot.

**Recommendation to the lead:** cite the **median-of-layouts** column with its band. Which statistic
to quote is the lead's call.
- For the 12 stable kernels, the band is narrower than any claim the paper makes.
- For `bs`, `janne` and `insertsort`, quote the band, or re-run each layout 3× to separate layout
  variation from boot variation.
- The **control belongs in the paper as the demonstration of the layout effect**, not as a certificate
  of the pairing: 1.000× in three layouts, 1.167× in one.


### Phase-10 REFRESH on the R-35 fix bitstream (2026-09-24): no false deny, no cost, and the short kernels' bands are partly BOOT variance

This re-runs the same builds as phase 10 on `caplifive_r35_4ad0df694.bit`: 4 layouts × (capability
boot + bare-metal sweep) (`phase10-r35-refresh.result-lines.txt`). The purpose was the R-35 fix's
false-deny test, plus a re-measurement.

- **No false deny.** All 68 capability rows are correct. Every retval and every instret is
  identical to phase 10, and there were no traps. The control gate passed at all four K (instruction
  ratio 1.00002, baseline CPI 1.2000, 15/15).
- **No measurable cost.** Over the 15 kernels' medians the range is 0.990×–2.150×, the median
  **1.161×** and the geometric mean **1.298×**. Phase 10 read 0.990×–2.154×, 1.160× and 1.299×.
  - 12 of 15 kernel medians agree with phase 10 to within 0.003.
  - The three that move more are the short kernels: `beebs_janne` 1.993 → 1.978, `beebs_bs`
    1.439 → 1.430 and `beebs_insertsort` 2.154 → 2.150.
  - The per-rung capability cycle ratio (new over old) has a median of 1.000 at every K (1.0000–1.0001).
- **The three short kernels' bands are NOT purely layout.** The same layout, on the same image,
  re-measured on another boot, moved as follows:
  - `beebs_janne` at K=1: 1.906 → **1.803**, which widens its band from 6.6 % to **13.2 %**;
  - `beebs_bs` at K=1: 1.468 → 1.453;
  - `beebs_insertsort` at K=0: 2.160 → 2.099.

  Part of what phase 10 read as a layout band is boot-to-boot variance. Phase 11 (3 boots per layout
  for these three) is the experiment that separates the two. It has now run; see the next section.
- **The bare-metal baseline did not move.** 67 of 68 BEST rows are cycle-identical to phase 10; the
  exception is `beebs_bs` K=3, 1523 → 1524. The capability-side movement above is therefore not
  a denominator artefact.

### Phase 11 (2026-09-24): which bands are LAYOUT and which are BOOT — 3 boots × 4 layouts

This adds a third capability boot per layout on `caplifive_r35_4ad0df694.bit`, with the same flags and
the full 17-rung list, so every entry VA is unchanged (`phase11-boot-vs-layout.result-lines.txt`).

- **The three boots per layout:** phase 10, the refresh above, and this run.
- **Validity:**
  - all 68 rows are correct, with instret identical at every K;
  - the K=3 rung images are byte-identical to the refresh's, so the builds are deterministic;
  - the refresh showed no bitstream effect, so mixing the two bitstreams is admissible.
- **How the split is read:** the within-layout spread is the largest over K of one layout's 3 boots.
  The across-layout spread is taken over the 4 per-layout medians.

| kernel | within-layout (boot) | across-layout | reading | median of 12 | band of 12 |
|---|---:|---:|---|---:|---|
| `beebs_bs` | 1.6 % | **5.9 %** | **layout** | 1.428× | 1.375–1.468 (6.8 %) |
| `beebs_janne` | **14.4 %** | 7.1 % | **boot** | 2.003× | 1.803–2.063 (14.4 %) |
| `beebs_insertsort` | 3.1 % | 4.0 % | mixed | 2.154× | 2.095–2.185 (4.3 %) |
| `beebs_recursion` | 0.3 % | 1.4 % | layout, small | 1.972× | 1.955–1.984 (1.5 %) |
| `coremark_matrix` | 1.2 % | 0.3 % | boot, small | 1.460× | 1.457–1.474 (1.2 %) |
| `matmult_int` | 0.5 % | 1.0 % | mixed, small | 1.687× | 1.681–1.700 (1.2 %) |
| other 9 kernels | ≤ 0.4 % | ≤ 1.0 % | stable | unchanged | ≤ 1.0 % |

- **Pre-registered prediction for `bs`: CONFIRMED.** Its layout band persists across boots, and K=3 is
  the lowest on all three.
- **`janne`'s band is boot variance.** One layout (K=1) alone reads 1.906, 1.803 and 2.063.
  - `janne` runs ~640 capability cycles, so ±40 cycles is the whole effect.
  - No layout choice would have removed it.
- **The table's summary numbers are robust.** Over all 12 readings the 15 kernels' medians give
  0.990×–2.154×, median **1.161×**, geometric mean **1.299×**, identical to phase 10.
- **For the paper, quote:**
  - `janne` as ≈2.0× with a 14 % band;
  - `bs` as ≈1.43× with a 6.8 % layout band;
  - `insertsort` as ≈2.15× with a 4.3 % band;
  - every other kernel as its median.
- **Not established: what the boot-to-boot mechanism is for `janne`.** The capability image and
  instret are identical across boots, so the variance is in the machine's state, for example
  cache or DRAM placement, not in the code.

### R-42 acceptance, Boot A (2026-09-25): the I-cache fix removes the controls' layout penalty and nothing else

This run repeats the same builds and flags as phase 10 and the R-35 refresh, both halves, on
`caplifive_r42_6cbdaeeb4.bit` (`r42-acceptance-bootA.result-lines.txt`). The pre-registration was
written before launch and is quoted in the file.

| check (pre-registered) | result |
|---|---|
| capability `ctrsanity` K=0: 1.167× → ≈1.000× | **1.0004×** (700,312 → 600,293 cycles: 100,019 recovered on a 100k-iteration loop) |
| K=1..3 stay at 1.000× | 1.0004–1.0005× |
| every retval and instret unchanged; 68/68 correct | yes |
| baseline unchanged, INCLUDING K=1, where `base_ctrsanity`'s `bne` sits at `0x8020029c` (mod 16 = 12) | CPI 1.2000 at every K. 12/17 baseline rows at K=1 are cycle-identical; the other 5 are at most 0.56 % faster |

- **`ctrsanitys` recovered too, without being predicted.** Its slow layout, K=1 at 1.210×, reads
  1.045×. The controls' 16.7 % layout band was entirely R-42, and it is now about 0.4 %.
- **The baseline was immune for the reason predicted.** Its BEST-of-15 runs warm: the loop's exit
  path fills the next I-cache line on the first pass. So the R-42 penalty only ever hit the one-shot,
  cold capability run.
- **The kernels did not move.** The 15 kernels' medians are 0.990×–2.160×, median **1.161×**,
  geometric mean **1.300×** (R-35 refresh: 1.161× / 1.298×).
  - Only the short, boot-variable kernels shifted: `janne` K=0 read 2.188×, and `insertsort` K=2
    read 2.205×. Both are inside the phase-11 boot bands.
- **Not tested by this boot:** R-35's regression and R-43's false deny. Those are the R1-harness
  acceptance boots.

### R-42 acceptance, R1-harness boots (2026-09-25): R-43 false denies stop both R1 harnesses

These are five boots on `caplifive_r42_6cbdaeeb4.bit`, one harness image per boot, each with k800
first (`r42-acceptance-r1boots.result-lines.txt`).

| boot | image | result |
|---|---|---|
| B1 workload regression | `079b1f3a` q0 run | **PASS.** k800 = 4 twice, `speedtest1-ran=1320222911` and `R1 m1 end … alloc=160`, all identical to 054cea69b; no trap |
| B5 R-43 control live16 | `f1aa05aa` | **PASS.** `live-sweep ok live=16 reads=32 sum=544`; no trap |
| B2 R-35 regression | `35fb3fec` stale probe | **still traps** cause 25 at +0x4354, tval `0xac100000`, as on 4ad0df694 |
| B3 R1 warm, campaign boot 1 | `1b7a04fe` | **TRAP cause 25 on invocation 1** (S nodes shared). mepc +0x4ff4 = `ld t0,0(a1)` in `run_series`, where a1 comes from `ldc a1,0x80(gp)`, a global's capability. tval is inside the domain's block |
| B4 R1 cold, wide rep 1 | `46f99c7b` | **TRAP cause 25 on invocation 1.** mepc +0x51bc = `lwu t0,0x24(s10)` in `run_series`; tval is inside the domain's block |

- **Attribution: R-43**, the R-35 fix's deny-on-miss. After enough fresh revocation ids evict a live
  capability's entry, the access is denied.
  - The RTL lane reproduced it in RTL simulation on 6cbdaeeb4 (`r43-evict-live.S`, capstone-ariane
    93f509f54). A live alias is read correctly after 16 fresh ids but traps 25 after 512, even though
    the rev-node unit reports it live.
  - Both R1 series churn thousands of ids; the passing B1 churns 160.
- **Consequence:**
  - R1's slopes (22.91 / 15.92 warm, 28.15 cold) **cannot be re-measured on R-42**;
  - no revocation-heavy workload, P1's Sublet cell included, runs on it until the R-43 fix is on a
    bitstream;
  - the numbers measured on 054cea69b stand as they were, with their recorded caveats.
- **B6 and B7, the R-43 sweep at one VA: BOTH trap cause 25 in the MINTING phase, before the sweep**
  (`r42-acceptance-r43sweep.result-lines.txt`).
  - live128 traps at `ld t0,0(s10)` right after an `mrev`/`delin`; s10 is a globals capability that
    the same code read successfully earlier.
  - live512 traps at `ld t0,0(s8)`.
  - live16 (B5) passes.
  - live128 was predicted to fit, and that prediction was the RTL lane's and is RETRACTED: each alias
    carries two live ids (leaf plus alias), so live128 is about 256 live ids against a 256-entry
    cache.
  - The false-deny threshold on this silicon is therefore **roughly 256 simultaneously live
    revocation ids**. The fix, probe-on-miss, is on capstone-ariane branch `r43-query-on-miss`.

### P1 -O2 pair on R-42 (2026-09-29): cell ⑤ measured; cell ⑥ stopped by R-43, as the section above predicted

These are two boots on `caplifive_r42_6cbdaeeb4.bit`, one cell each, both with `--stats`, and both
using the k800 control relinked at 0x20000. Result lines are in `p1-o2-r42.result-lines.txt`.

The pre-registrations were pushed before the boots:
- `lane/compiler-p1-prereg` at `10c0e4fe`: the images, the emulator records and the bitstream-independent
  predictions;
- `lane/board-p1-o2` at `c280ca25`: platform, invocation and the silicon readings.

The images come from `~/capstone-artifacts/p1-O2-2026-09-30` and are verified -O2 builds, from the image
and not from the name (see the retraction on `lane/compiler-p1-prereg`):
- cell ⑤ `5f4b44257c933477`;
- cell ⑥ `df484d98b489aeab`;
- native `9a80c1cd2a576ed2`.

The go/no-go ran each image under `CAPSTONE_MOVC_NULL_SCALAR=1`, QEMU's model of the RTL's MOVC nulling:
- every result field was identical to the default-mode run;
- the pre-D′ control fired, dropping lookasides from 25,010 to 0.

**Cell ⑤, boot `sw8x-b80s-p1o2-c5`: every pre-registered reading met.**

| reading | predicted | silicon |
|---|---|---|
| control, relinked k800 `589ceee3` | retval 4 at both ends | 4, 4 (cycles 4509, the stock image's on R-42) |
| cell ⑤ | `112006 38bb59fd`, HEAP 2097152, no `sublet:` line, no trap | as predicted |
| cell ⑤ lookaside | Successful 25,010, Slots Used 1 | 25,010, 1 (max 154) |
| native -O2 | `112006 38bb59fd`, Successful 25,122 | as predicted |
| `SPEEDTEST1-CYCLES`, cell ⑤ `--stats` | not predicted | **1,156,628,454** (CPI 3.497 on the emulator's 330,731,081) |
| `BASELINE-WARM`, native | not predicted | **856,120,199** (CPI 3.557 on 240,714,705; INSTRS 253,515,542) |
| ⑤ / native -O2 | not predicted | **1.3510** |

Against the earlier -O2 pair, sw80a (1.3627) and sw8x-b80s-O2 (⑤ 1,166,594,074), cell ⑤ is 0.85 % faster
and native is unchanged within 0.03 %. **That comparison is confounded three ways:**
- a different image (`d61c8bf7`, built with an older toolchain; D′ does not touch cell ⑤);
- a different bitstream (sw80a ran on `caplifive_r30r31_1bfff7776`; R-42 also carries m1's changes, R-35's deny-on-miss check and the I-cache fix);
- a different host (the readback host `2af56927` then, the rr readback host `2c9e82d1` now).

It is reported, not attributed. This is one run, not P1's five-run timing protocol.

**Cell ⑥, boot `p1o2-c6`: trapped cause 25 inside `setupLookaside`.**

The relinked control returned 4. The host created the arena (`ALEN:00200000`) and the tables
(`ALEN:001AB800`), and entered the domain (`ENT1`). Then the domain trapped:
- `sw=255` = 0x99, i.e. seen=1, **mcause 25**;
- mepc 0x82416928 − DBAS 0x82400000 = offset 0x16928, which is **VA 0x26928**. The convention was
  checked against R-35's +0x4354, which is the `lbu` at 0x414354;
- tval 0x827ff530.

The faulting sequence is the lookaside carve loop:

    2690c  ldc   a5, 0x40(gp)       a capability from the globals table
    2691c  cssplit t1, t0, s4        (0x0d42935b; objdump prints <unknown>) mints a revocation id
    26920  stc   t0, 0(a6) ; 26924 stc t1, 0(a7)
    26928  ld    t0, 0(a5)          <- cause 25       ; 2692c addi ; 26930 sd   (a counter increment)

**Attribution: consistent with R-43's deny-on-miss, and not a real use-after-revoke.** This was audited
adversarially before recording. Established:
- **The refused capability is live by construction.** gp+0x40 is `sublet_stats.split`
  (`capstone/runtime/include/sublet/sublet.h:14-23`, the header the build compiles, since
  `build-sqlite-silicon.sh` puts `capstone/runtime/include` first; an earlier version of this line cited
  the older `capstone/sublet/sublet.h`, whose code has the same shape). `sublet_split` is exactly the disassembled
  `ldc; cssplit; stc; stc; split++`, and the `.bss` order `sqlite3Stat, vfsList, memsys5Grant,
  sublet_stats.0…` matches the gp-table records. It is a static in the domain's own block, and no
  software path revokes it: the image's 6 `revoke` and 8 `mrev` sites all act on handles loaded from
  Sublet slots.
- **tval is that global's address.** tval is the cursor of `a5`, which was loaded from gp+0x40, and it is
  not in Sublet memory: this boot's arena and tables sit in CMA at `BASE:AC100000` and `BASE:AC300000`.
  The auditor's layout arithmetic corroborates it to the byte. The entry glue carves globals down from
  the top of the order-10 (0x400000) domain block, so the top is 0x82800000, and 0x82800000 − 0x9f0
  (gp table) − 0xe0 (records 0–3) = **0x827ff530**.
- **QEMU enforces revocation on every capability access** (cause 25 defined identically) and runs the
  same image to completion. So by the software semantics nothing revoked this capability.
- **`rev_node_head` = 313** (`sw=249/250`), so at most ~310 revocation ids were ever allocated. The trap
  fell within the FIRST carve loop, roughly 150 of its ~1,200 iterations in: right at the ~256-id
  threshold above.

Not established: **which of the RTL's three cause-25 arms fired.** The arms are hit-dead, same-cycle
invalidation, and miss (`load_store_unit.sv` @ 6cbdaeeb4 :1244, :1250, :1262), and the latched
registers do not separate them. The miss arm, which is R-43, is inferred. The two dead arms need the
rev-node unit to have written a live node dead, which would be a different hardware defect. This is
N=1. The cheapest separating experiments are a repeat of the same boot, and an image variant that reads
the global's node (`lcc`) just before `split++`. A node read re-installs a live id through the read tap
(`r43-evict-live.S`), so the trap vanishing would name a miss. A redesigned R-43 bitstream would also
settle it.

**What this adds to the section above.** That section already stated the consequence: "no
revocation-heavy workload, P1's Sublet cell included, runs on it until the R-43 fix is on a bitstream".
The board pre-registration should have cited it and called this trap expected. Instead it listed cell ⑥'s
outcome as unknown. What the boot adds:
- the P1 image itself, trapping at a named site;
- the link to D′: the carve runs only because D′ restored the lookaside. The pre-D′ -O2 images ran on
  silicon with the lookaside OFF (sw80b, sw81);
- a deterministic real-workload reproducer, which the RTL lane has added to the R-43 redesign's board
  acceptance beside the directed live512.

**P1 ⑥ waits for a bitstream with an R-43 fix.** The first fix, `0f5185a6d`, was refuted by synthesis
(`cf874ab`). The ⑥ / ⑤ and ⑥ / native ratios at -O2 are not measurable on R-42.

**The arm discriminator, boot `p1o2-c6probe`: INCONCLUSIVE, as pre-registered.** The RTL lane asked for
this boot before spending a synthesis cycle on the R-43 redesign. The pre-registration is on
`lane/board-p1-o2` at `dfb9ee90`, and its readings are the RTL lane's.

The image `2d0efa02a6797376` is df484d98 plus an LCC validity query on the split counter's capability
before every `split++`. With the probe define off, the same tree reproduces df484d98 byte-for-byte.
The query is at all four inlined split sites, in the form
`lcc live,p,0 ; and t3,live,zero ; cincoffset p,p,t3 ; ld/add/sd through p`. The `cincoffset` makes the
load wait for the query, because R-45 means an independent load could be checked first.

In QEMU all three arms are identical to the unprobed image's counters, with split=5568, where QEMU's LCC
sel 0 always answers live.

The pre-registered outcomes were:
- VANISH: the miss arm;
- cause 25 at a probed load: a dead node;
- anything else: inconclusive.

On silicon:
- **cause 25** (`sw=255` 0x99) at mepc − DBAS = 0x18c7c, i.e. **VA 0x28c7c in `openDatabase`**:
  `lw a0,0(s8)`, where `s8 = ldc 0x2a0(gp)` at the function's entry. That is a different static global
  from the split counter;
- tval 0x827fba70, inside the carved-globals region;
- `rev_node_head` 466, against 313 unprobed;
- none of the four probed loads (0x26878, 0x26940, 0x110278, 0x110544) trapped.

**Reading: outcome 3, inconclusive.** With the probed global's node re-read before each access, the run
allocated more ids before trapping, and the false deny moved to an unprobed live global. The miss arm
predicts exactly that, since protecting one entry moves the eviction victim. But a defect that writes
arbitrary live nodes dead would also land on "some live global", so the boot does not separate the arms.
What it adds is a second live static global refused (the second distinct site of the day), under a
larger live-id population. The RTL lane's redesigned bitstream, with this image's parent df484d98 in its
board acceptance, answers the question directly.

### R-43 v2 acceptance (`caplifive_r43_8f6a0af.bit`, capstone-ariane 8f6a0af98, 2026-09-29): every image R-43 stopped now completes

The board was reflashed on 2026-09-29 to the R-43 redesign, which REPLAYS a revocation-cache miss through the
exception path after probing the rev-node unit, instead of refusing it. It also closes R-45. The resident name
`caplifive_r43_8f6a0af.bit` was read back from the board after the power cycle. The sealed `.bit` hash matched the
synth lane's.

The ten acceptance boots, pre-registered in `tests/fpga-repros/R43-revocation-cache-false-deny/`
("Board acceptance"), all passed. k800 opened every boot with 4:

| boot | image | on R-42 (`6cbdaeeb4`) | on v2 |
|---|---|---|---|
| a1 B1 workload | `079b1f3a` | passed | passes, identical (`R1 m1 end … alloc=160`) |
| a2 R1 warm, 12 invocations | `1b7a04fe` | trapped 25 on invocation 1 | **60/60 points ok** |
| a3 R1 cold, wide | `46f99c7b` | trapped 25 on invocation 1 | **12/12 points ok** |
| a4 / a5 live16 / live128 | `f1aa05aa` / `8333c411` | passed / trapped 25 in the fixture | sum 544 / 4352 |
| a6 live512 | `1186b02f` | trapped 25 **in its fixture's minting phase** (+0x33fc); the sweep never ran | **sum 17408**: the sweep ran on silicon for the first time |
| a7 ladder K=0, 17 rungs | — | geomean cap/bare 1.2705 | 1.2671 (per-rung 0.997) |
| a8 P1 cell ⑤ -O2 | `5f4b4425` | 1,156,628,454 cycles | 1,157,324,017 (+0.06 %) |
| a9 P1 cell ⑥ -O2 | `df484d98` | trapped 25 at `setupLookaside` | **completes**: oracle `112006 38bb59fd`, lookasides 25,010, `sublet 5568/37970/32569/37970/5401` |
| a10 R-35 stale probe, last | `35fb3fec` | cause 25 at +0x4354 | cause 25 at +0x4354; refusal record LATCHED, **probe-path** arm |

**Readings.**
- **R-43 is fixed for every workload it stopped.**
  - a6's 512 live ids over 64 sets × 4 ways force at least 256 of its 1,024 reads to miss (pigeonhole), and all
    resolved correctly. That is inferred from the geometry: no replay was observed.
  - a9's verification hash is the strong evidence that replayed loads return correct data.
- **Cost where nothing misses is unchanged against R-42.** The K=0 ladder moves only in `beebs_janne` −3.2 %,
  `beebs_insertsort` −2.1 % and `beebs_bs` +1.0 %, the short boot-variable rungs. Cell ⑤ moves +0.06 %. The
  replay cost itself has no R-42 comparison, because R-42 trapped on every workload that misses.
- **P1 cell ⑥ on v2** (a9, N=1): cell ⑥ / cell ⑤ = **1.0730**, cell ⑥ / native -O2 = **1.4502**. The image predates
  #119 and still completes. v2 numbers only.
- **a3's cold ramp** (N=1, same image as 054cea69b's five repetitions): 10 of 12 points fall below 054cea69b's range,
  by up to 6.7 % mid-ramp (nd 512-4,096), converging to −0.02 % at nd 16,384.
  - The RTL lane's candidate mechanism: replay probes pre-warm node lines that a later revoke walk then hits. It
    is a prediction and is not tested.
  - a3 also used the relinked k800 where all five earlier reps used the stock one.
- **a10's refusal record** reads LATCHED with arm `0100`, the probe path: the boot's first refusal since reset
  came from a probe that resolved its id as not live, **not from a deny-on-miss**. That this first refusal is
  the stale probe's own is likely but not proven (see Part A).
  - Arm `0100` cannot separate a dead node from a stale generation or an invalidation during the resolve, and the
    index here was reissued thousands of times. So "found its node dead" is NOT claimed.

Result lines: the R-43 folder's `results/board-8f6a0af98.result-lines.txt`.

**Corrections made before this record landed (the claim-audit of 2026-09-29):**
- a6's R-42 control was first written as "trapped at the sweep lbu". The sweep never ran on R-42.
- a1's post-workload reads of 204/208 were first called stretcher contamination. They were taken with the switches
  at 16 and 0, a runner defect in the per-domain path, so no passing boot has a post-workload record read.
- a10's record id was first given as 0x5f "parity ok" from cached bytes. It is read properly on m1v2-4 below.

### Part A on R-43 v2 (2026-09-29): H1 calibration, M1 condition 3 including the stale WRITE, and the S1/S2 pilot

Pre-registered before the first boot at `lane/board-r42-paper` 25f0b401,
`tests/rtl-smoke/paper-r43v2-2026-09-29/README.md`, whose result lines sit beside it. It took 12 boots. The pilot's
first three launches refused before any boot, because staged cells had been left over.

**H1, three boots** (image `da9c54e5`, the R1 harness rebuilt with #119):

| working set | cycles per dependent load, median (min..max), 9 traversals over 3 boots | E4 on 1bfff7776 (1 boot) |
|---|---|---|
| 4 KiB / 16 KiB | **9.000** (9.000..9.001) / 9.000 | 9.00 |
| 64 KiB | **40.834** (40.769..40.890) | 40.8 |
| 256 KiB / 1 MiB | **48.164** (48.159..48.167) / **48.174** (48.170..48.174) | 48.2 |

- **Latency:** equal to E4 at E4's quoted precision (E4's 64 KiB traversals read 40.76-40.81, where v2's reach 40.89).
  v2's revocation-cache check adds nothing measurable to a load that hits it.
- **Timer:** `cyc_cyc` = 2 and `ret_ret` = 1 in all nine domains.
- **Nodes regression:** `ok=1` at every n on all three boots.
  - REVOKE medians are 145 / 193 / 724 / 2,881 / 11,274 for n = 1…256, against E4's single cold 1bfff7776 run of
    126 / 182 / 731 / 2,838 / 11,714. That is +15 % at n = 1 and −3.8 % at n = 256.
  - This is a change detector firing across bitstreams, not attributed.
- **Linear family:** 7,1,7,7,7,1,7,1,0,1,0,1 on all three boots. R-21 (`tighten`/`shrinkto` copy a linear source)
  is present on v2, N = 3.

**M1 condition 3, six boots plus a10.** The boot's refusal record now names the arm of the boot's FIRST cause-25
verdict since reset (`load_store_unit.sv:1466-1467` at 8f6a0af98), not necessarily the probed access's own:

| arm | image | boots | reading |
|---|---|---|---|
| stale READ | `35fb3fec` | a10, m1v2-3, m1v2-4 | cause 25 at +0x4354 on all three, the stale `lbu s7,0(a0)`; the boot's record LATCHED, arm `0100` (probe path); id **0x5f (95)**, read fresh at verified apertures on m1v2-4 (void on m1v2-3, an instrument fault, below) |
| live-alias read control | `aed492ab` | m1v2-2 | the dereference commits; the mint traps **26** at +0x4360; record **EMPTY** |
| stale WRITE (0xA5 through the revoked alias) | `067cc96f` | m1v2-5, m1v2-6 | cause 25 at **+0x4370**, the store itself: `sb a2,0(a1)` of 0xA5, where a1 = `ldc 0(ldc 0x190(gp))` = `m1_ret_alias[0]`. The boot's record LATCHED, arm `0100`, id 0x60 (96) |
| write control (the same store through the live alias) | `9b24aa31` | m1v2-1 | returns: `stale-write ok`, `readback via_live_alias=165 wrote=165` |

**Reading.** On v2 a revoked reference is refused for a READ (3/3) and, **for the first time on any bitstream, for a
WRITE** (2/2). Each trap is precise and at the stale access itself (mepc names the `lbu` and the `sb`; the `ldc` that
loads the alias checks only the live global that addresses it). That the store did not commit is inferred from the
precise exception. The wedge loses the domain's output, so no readback exists on the stale arm.
- The WRITE pair is matched: the control (`9b24aa31`) differs from `067cc96f` by exactly `-DM1_STALE_TAKE_LIVE=1`,
  checked two-sided, and completes with readback 165.
- The READ control `aed492ab` is NOT matched to `35fb3fec`. It is four source commits older (a single-age
  dereference through `oldest`, a cap table of 672 bytes against 688), so its EMPTY record does not show that the
  stale-read run refuses nothing before its probe.
- Each stale boot's record reads the probe-path arm. Because the record keeps the first cause-25 verdict since
  reset, and a wrong-path access that is later flushed can occupy it, this is "the boot's first refusal was on
  the probe path", not a proven attribute of the stale access.
- The cheap settler: a returning build of the same source with the probe off, reading 204 after the same workload.

**Not established:** generation wrap, stale references held in memory rather than in a register, and anything
beyond N ≤ 3 per arm.

**S1/S2 pilot, three boots.** These are nginx use-after-destroy cells rebuilt with #119 at new entry VAs. Each boot
ran the five returning cells, then ONE touch cell:

| cell | E1 on 1bfff7776 (2026-09-14) | v2 |
|---|---|---|
| s1 / s2 / s4 / s6 | C10000 / C20000 / C40001 / C600FB | the same, all three boots |
| s10 (the reloaded stale pointer's type) | CA0180 | CA0180, all three boots (tagged type 1; the emulator reads CA0780) |
| s3 (touch after destroy) | **returned** C30000 (read the fill) | **cause 25 at +0x6734**, the stale `lbu`; the boot's record: LATCHED, arm `0001` (hit-dead), id 260 |
| s5 (read after the address is reused) | **returned** C5005B (read the new occupant) | **cause 25 at +0x6924**, the stale `lbu`; the boot's record: LATCHED, arm `0100` (probe path), id 260 |
| s11 (type read, then touch) | **returned** CB0100 | **cause 25 at +0x6794**, the stale `lbu`; the boot's record: LATCHED, hit-dead, id 260 |

**Reading.** The touch cells that were unsafe-success on 1bfff7776 **stop at the access** on v2, at the exact
pre-registered instruction (`ldc a0,0(a0)` then the faulting `lbu a0,0(a0)`, inside `domain_main`, at 0x310000 plus
the offset in each board image). The paper's `tab:safety` rows that say "stops at access" now have silicon
evidence, on this bitstream, at N = 1 per cell. Limits:
- This is a pilot, not the full E1 matrix (12-15 boots), which has not been run.
- The E1 images were DIFFERENT builds. On 1bfff7776, s3 was `103998ef`, with its touch at +0x66cc. No image ran on
  both bitstreams, so the flip belongs to the bitstream plus the rebuild together, not to the bitstream alone.
- The per-cell arm and id are the boot's first refusal since reset. The reads between cells are void (the
  per-domain path's defect), so they cannot be tied to the touch.
- The boots ran in the order b3, b1, b2.

**Instrument, stated so the id readings can be weighed.** The wedge dump's record reads were fixed mid-campaign. The
campaign's runner carried the change as an uncommitted edit, and dev `ae1b13c2` commits that diff byte-for-byte
(committed at 21:54, after m1v2-4..6 had run). Each byte is read fresh or reported unread, with the switch model
reset first. From m1v2-4 onward,
every record byte came back fresh, and a switch-trace check (`tests/rtl-smoke/paper-r43v2-2026-09-29/rr-aperture-check.py`,
validated two-sided) confirms it was read at its labelled aperture. m1v2-2's and m1v2-3's bytes 205 and 208 were
read at the wrong apertures by the first version of that fix. Their verdicts rest on 204 alone, which was read
correctly.

### Rungs that do NOT appear in the table, and why (2026-07-28, superseded above)

Eight rows are measured. Coverage is bounded by silicon failures, not by effort, and the
bound is **not** a single cause — that is the honest statement and it differs from what
§5 said before today.

| rung | QEMU | baseline half | capability half on silicon | issue |
|---|---|---|---|---|
| `matmult_int` | pass | clean | `cscall` hangs at every reachable config | R-1 |
| `coremark_matrix` | pass | clean | `cscall` hangs at every reachable config | R-1 |
| `beebs_crc32` | pass | clean | hangs | R-1 |
| `beebs_insertsort` | pass | clean | wrong value, 560 instrs (compute never ran) | R-1 |
| `beebs_janne` | pass | clean | hangs — **R-1 predicts PASS** | R-6 |
| `rv8_sha512` | pass (oracle 1390718314) | 540,073 / 462,646 | hangs, both attempts | R-7 → R-1 |
| `rv8_sha512s` | pass (oracle 2842840124) | 117,035 / 69,108 | hangs (4 KiB control for R-7) | R-1 |
| `beebs_ns` | pass (oracle 1184999093) | 88,451 / 62,097 | hangs — **R-1 predicts PASS** | R-9 |

Every one of these has a **clean, correct baseline half**, so the failure is specific to
the capability build and not to the kernel or the harness. That is what makes them
reportable as a platform limitation rather than as "benchmarks we could not get working".

**Two of the eight are not explained by R-1** (`beebs_janne`, `beebs_ns`): neither writes
the object it indexes, so R-1's same-object load-with-intervening-store shape is absent.
Do not write "all remaining failures are the register-indexed-load defect" — it was
written once and R-9 falsified it the next day.

### Why the overheads are what they are

> **The decomposition table below uses the JULY numbers.** The current decomposition for all 15
> kernels is in the `instr` / `CPI` / `dominated by` columns of the CURRENT table at the top of §2.
> The per-kernel explanations below still apply to the kernels they name, except `cnt` and `bs`,
> whose capability instruction counts fell 9.2 % and 6.3 % since.

`cycles_ratio = instr_ratio × CPI_ratio`, and **which factor dominates is the finding**:

| benchmark | cycles | = instructions | × CPI | dominated by |
|---|---:|---:|---:|---|
| `beebs_prime` | 1.054 | 1.001 | 1.052 | neither — essentially free |
| `rv8_primes` | 1.263 | 1.130 | 1.118 | balanced |
| `beebs_cnt` | 1.353 | **1.319** | 1.026 | **extra instructions** |
| `beebs_bs` | 1.537 | 1.058 | **1.452** | **stalls** |
| `beebs_recursion` | 1.957 | **1.458** | **1.342** | both |
| `beebs_aha_mont64` | 1.023 | 1.000 | 1.023 | neither — no data to access |

- **`cnt` (bulk array work)** — nearly all cost is the +31.9 % instructions our globals
  ABI emits (`ldc gp[i]` per global reference); per-instruction speed barely moves.
- **`bs` (search)** — the opposite: only **+5.8 % instructions** but **+53.7 % cycles**.
  Each `bs_data[mid]` load depends on a `cincoffset` that depends on an `ldc` from the
  cap table — a serial dependency chain, and this is an **in-order** core, so it stalls.
- **`recursion`** — both, because the gp-free call/return sequence *and* 128-bit
  capability spills are paid on **every call**. Its absolute CPI is 6.44, by far the
  highest.
- **`prime`** — at −O1 the compiler keeps globals in registers, so the indirection is
  amortised almost entirely: **1.054×**. At −O0 the same kernel measured **1.683×**,
  because every access reloaded from the cap table.

**That last point matters for how the whole table is read.** Optimisation level changes
the answer by more than the capability mechanism does on scalar code, which is why the
table is now uniform −O1 (realistic) rather than mixed.

**`beebs_bs` added 2026-07-27 — four rows now.** Capability CPI rises 2.31 → 2.58; same
*more instructions, ABI not enforcement* shape as the sieve. The capability binary
reproduces across two sessions and a power cycle (2,264 → 2,258 cyc, 0.3 %), and both
halves are −O1. Trail:
`history/27-07-2026_22-40-00_RESULTS-two-new-silicon-rungs-and-an-O-level-procedure-bug.md`.

> **`beebs_cnt` is silicon-CORRECT but its cycle ratio is NOT publishable.** It returns
> its oracle exactly (2,356,896,837) and retires **1.138×** the baseline instructions —
> credible, in family. But it takes **0.684×** the cycles, i.e. it would claim pervasive
> capability safety makes code **32 % faster**. That is an uncontrolled confound, not a
> result. Capability CPI 1.68 vs baseline CPI 2.79: the baseline is a Linux userspace
> process while the domain is bare-metal with a clean icache and no OS, and for a 400 B
> working set the baseline may be charged for interference the domain never sees. This
> is the same *class* as the cold/warm paging confound that once produced "capabilities
> are 1.8× faster" for `beebs_prime` — so the warm-baseline rule does **not** cover it.
> **`beebs_bs` and the sieve do not show it, but it is NOT established that the existing
> rows are free of it.** `beebs_prime` (1.032×) is the one to re-examine, because a
> confound in this direction would *understate* capability overhead. Quote `cnt`'s
> instruction ratio only, or hold the rung back entirely.

> **[†] Why `beebs_prime` has no instruction ratio — this is a finding, not a gap.**
> The ratio needs `instret` from *both* halves. The baseline half has it (14,680, see §4).
> The **capability** half does not, and cannot be measured today: reading `minstret`
> inside the domain requires adding instrumentation to `domain_main`, and **adding that
> instrumentation changes the answer this rung computes.** A controlled A/B on the board
> settled it — the instrumented build (`LADDER_INSTR_MODE=4`) returns a *wrong*,
> deterministic value; the un-instrumented build (`mode 0`, `mcycle` only) returns the
> oracle. Four instructions, none inside the computation.
> So the trustworthy `beebs_prime` capability run is the un-instrumented one, which reads
> **cycles only**. Publishing an instruction count for it would mean publishing a number
> taken from a run that is known to compute the wrong result.
> Two consequences worth carrying: the missing cell is **evidence for the miscompute
> bug**, and it means **a passing rung is not stable ground** — re-gate on the oracle
> after *any* change to `domain_main`. (`rv8_primes` and `beebs_recursion` tolerate the
> instrumentation and still return their oracles, which is why they have both columns.)

**The spread is the result.** Report the range and the mechanism, not an average.

Recursion is the outlier for a legible reason, visible in the counters: it retires
45.8% more instructions (against 10.2% for the sieve) *and* its CPI rises from 5.21
to 6.44. A gp-free call/return plus capability spills to the stack are paid **per
call**, and `beebs_recursion` is nothing but calls; the sieve amortises its `ldc`
cap-table indirections over long straight-line loops.

`beebs_recursion` is certified clean: its two baseline passes retired byte-identical
instruction counts (2,019/2,019), so neither counted a page fault or interrupt.

Two conditions on citing this table:
- Each pair is internally consistent (same compiler, same level, both sides), but the
  **set mixes levels** — `beebs_recursion` is at −O1 because that is the level at
  which it computes correctly on silicon.
- Using the *cold* baseline instead of warm gives `beebs_prime` = 0.544×, i.e.
  "capabilities are 1.8× faster". That is how the paging confound was caught.

Sources: `history/26-07-2026_14-46-43_RESULTS-silicon-spatial-safety-overhead-baseline.md`,
`history/26-07-2026_19-31-06_RESULTS-three-benchmarks-on-silicon-and-the-hang-blocker.md`.

---

## 3. "That overhead is ABI, not hardware" — REFUTED (2026-07-28): CPI RISES

> ### ❌ REFUTED 2026-07-28 — measured, not estimated
>
> The claim rested on `rv8_primes` retiring **more instructions than it cost cycles**,
> CPI *falling* 2.07 -> 1.98, read as "bounds enforcement is near-free per instruction;
> the cost is the ABI". Against the bare-metal baseline it **reverses**:
>
> | | cycles | instructions | CPI |
> |---|---:|---:|---:|
> | baseline (bare) | 13,679,903 | 7,764,899 | **1.762** |
> | capability | 17,283,292 | 8,773,753 | **1.970** |
> | ratio | **1.263x** | **1.130x** | CPI **RISES** |
>
> Cycles grow **faster** than instructions. The old "CPI falls" was an artifact of
> interrupts inflating the *baseline's* CPI — interrupt handling runs at ~14 cycles per
> instruction against real code's ~1.8, i.e. it inflated exactly the quantity the
> argument turned on. (The pre-registered estimate said baseline CPI ~1.742; measured
> 1.762.)
>
> **Do not claim capability enforcement is free per instruction.** On every rung with
> both counters, cycles grow faster than instruction count. Some of the cost is the ABI's
> extra instructions, but it is NOT the whole story and this section must be rewritten
> rather than re-cited.

### The question this answers

§2 says the capability build costs 5.6% more cycles on `rv8_primes`. That alone does
not say **why**, and the "why" decides whether the number is a property of *Capstone as
a hardware design* or of *our current compiler ABI*. Exactly two things can make a
program take more cycles:

1. it **executes more instructions** — a codegen/ABI cost, fixable in software; or
2. **each instruction costs more** — a hardware cost: extra pipeline stalls to check
   bounds, wider 128-bit operands, more cache pressure.

Reading `instret` as well as `mcycle` separates them, because
`cycles = instret × CPI`. If the extra cycles come with proportionally more
instructions, it is (1). If CPI rises, it is (2).

### The measurement

Both counters, `rv8_primes`, same session (so same clock, same board state):

| | cycles | instret | CPI = cyc/instr |
|---|---:|---:|---:|
| capability domain | 17,375,220 | 8,773,753 | **1.98** |
| baseline (warm) | 16,459,057 | 7,960,829 | **2.07** |
| **ratio (cap ÷ base)** | **1.056** | **1.102** | — |

> **Why the capability cycles here (17,375,220) differ from §2's (17,283,292) — same
> rung, same board.** They are different builds. Reading `minstret` from inside the
> domain requires instrumentation in `domain_main`, and **that instrumentation costs
> cycles**: +91,928, or +0.53%. §2 quotes the *un-instrumented* run; §3 must use the
> instrumented one, because it is the only one that reports instructions at all.
> Consequence: **§3's cycle ratio (1.056) is very slightly inflated by the measuring
> instrument; §2's (1.050) is the one to cite** for the headline overhead. The
> instruction ratio (1.102) and CPI are unaffected — both halves of §3 come from the
> same instrumented pairing.
> The same observer effect appears in §2's `[†]` footnote in a far more severe form:
> on `beebs_prime` the instrumentation does not merely cost 0.5%, it changes the
> computed *result*. Here it is benign and quantified; there it is disqualifying.

### Reading it

- **+10.2% instructions, but only +5.6% cycles.** The instruction count grew *nearly
  twice as fast* as the time did.
- **CPI went DOWN**, 2.07 → 1.98. The average capability-build instruction was
  *cheaper* than the average baseline instruction.
- Cost of the extra work, isolated: the capability build retires
  `8,773,753 − 7,960,829 = 812,924` extra instructions and spends
  `17,375,220 − 16,459,057 = 916,163` extra cycles on them
  ⇒ **916,163 / 812,924 = 1.13 cycles per extra instruction**, against a program
  average of 2.07.

So the added instructions are **roughly half as expensive as a typical instruction in
this program**. That is the signature of simple, independent, well-pipelined loads —
not of stalls.

### Why that is the expected shape

The extra instructions are the **gp cap-table indirections**. Under this ABI a global
is not addressed directly; the domain loads its capability out of a table first:

```
ldc  rd, i*16(gp)      # fetch the capability for global #i
<use rd>               # then access through it
```

These are independent loads off a hot, tightly-packed table — ideal for the pipeline,
hence 1.13 cyc each. Nothing in the measurement is attributable to bounds checking.

### Claim this supports

**Capability enforcement is essentially free per instruction on this CVA6.** The
measured overhead is an **ABI cost**, not a hardware cost — so it is the kind of number
a better compiler reduces, and it should not be presented as the intrinsic price of
capability hardware. A tuned ABI (caching cap-table entries, hoisting `ldc` out of
loops, or addressing globals through `PCC` where provenance allows) would shrink it.

### Caveats — do not drop these

- **One benchmark.** This is the caveat that matters most. `rv8_primes` is a sieve:
  long straight-line loops over arrays, which is precisely the shape that amortises
  cap-table indirection best. It is the *friendliest* case for this claim.
- **The counter-example is in §2.** `beebs_recursion` goes the other way — instructions
  +45.8% **and** CPI 5.21 → 6.44. Per-call costs (gp-free call/return, capability
  spills to the stack) are not amortisable. So "CPI does not rise" is a property of
  *this workload shape*, not a universal result.
- CPI here is being used descriptively (a measured ratio), not as a model of the
  microarchitecture.

Source: `history/26-07-2026_15-58-45_overhead-decomposed-and-fault1-reproduces-in-perf-rungs.md`.

---

## 4. NEW — Measured CPI replaces an assumption in the paper's SQLite estimate

### What `tab:appoverhead` is

A table in the paper draft that estimates **what fraction of SQLite's runtime would be
spent on Capstone's domain-boundary operations**. SQLite is too large to run on the
board today (§5), so unlike §§1–3 this row is **not** a measurement — it is an estimate,
and this section fixes one input to it.

### The estimate's arithmetic

The cost being estimated is *borrowing*: each time SQLite hands a buffer across a domain
boundary, the capability must be lent and later reclaimed. §1 measures that at
**171 cycles per borrow** (cycle-accurate, on this board). So:

```
                    borrows × 171 cycles          <-- cost added by Capstone
overhead fraction = --------------------------
                    total cycles SQLite would
                    have taken anyway             <-- the denominator
```

The numerator is measured. **The denominator is the problem:** we know roughly how many
*instructions* SQLite executes, but the formula needs *cycles*. The draft bridges that
with `cycles = instructions × CPI`, giving:

```
overhead fraction = (borrows × 171) / (instructions × CPI)
```

### The assumption, and why it was wrong in a specific direction

The draft sets **CPI = 1** and calls it "the conservative upper bound" (with a CPI = 1.5
sensitivity case). CPI = 1 is the *smallest physically plausible* value — one instruction
completing per clock tick. Since CPI sits in the **denominator**, the smallest CPI gives
the **smallest denominator**, hence the **largest** overhead fraction. That is what makes
it an upper bound: deliberately pessimistic, so the paper cannot be accused of
flattering itself.

The bound is honest but **loose**, because a real CVA6 does not run at CPI 1. So we
measured it — on the same board, on the warm baseline pass, five kernels:

| benchmark | warm cycles | warm instret | **CPI** |
|---|---:|---:|---:|
| `coremark_matrix` | 55,975 | 27,788 | **2.01** |
| `rv8_primes` | 16,459,057 | 7,960,829 | **2.07** |
| `matmult_int` | 71,860 | 29,661 | **2.42** |
| `beebs_insertsort` | 8,398 | 3,410 | **2.46** |
| `beebs_prime` | 46,306 | 14,680 | **3.15** |

*(These are the **baseline**, plain-RISC-V builds — the denominator represents SQLite
without Capstone. "Warm" = the second pass, no page-fault cost inside the bracket; see
§0. Every row here is just `cycles ÷ instret`.)*

**Measured CPI is 2.0–3.2 — never below 2, i.e. at least twice the assumed value.**
The spread is wide because CPI depends on the workload's memory behaviour, but the
*floor* is what matters here, and the floor is ~2.

### The consequence

Doubling CPI doubles the denominator and therefore **halves** the estimated overhead.
Worked at the low end of the measured range (CPI ≈ 2, the conservative choice within
the measurements):

```
overhead(CPI=2)      (borrows × 171) / (instr × 2)      1
---------------  =  ----------------------------  =  ---  ⇒ halve the draft's figures
overhead(CPI=1)      (borrows × 171) / (instr × 1)      2
```

| workload | draft (assumed CPI = 1) | **at measured CPI ≈ 2** |
|---|---:|---:|
| `speedtest1` (whole benchmark) | ~1% | **≈0.5%** |
| in-domain result scan (worst case) | ≤6% | **≈3%** |

*(The borrow counts and instruction counts behind these two rows live in the paper
draft; this section changes only the CPI input, so both rows scale by the same factor.)*

### Why this makes the paper stronger, not weaker

An **assumption becomes a measurement**. The old number was defensible but arbitrary —
a reviewer could ask "why 1?" and the honest answer was "because it is the worst case".
Now the answer is "because we measured 2.0–3.2 on the actual silicon, and used the low
end". The estimate gets *better* **and** more favourable at the same time, which is
rare; usually honesty costs you something.

### Caveats — do not drop these

- **This is still an estimate, not a measurement of SQLite.** Both rows depend on modelled
  borrow counts, which is the larger uncertainty — bigger than the CPI input this section
  fixes.
  *(UPDATED 2026-08-20. This caveat previously read "SQLite has not run on the board."
  That is no longer true — SQLite now runs its full self-checking workload on silicon and
  passes, 3/3, control green. **The caveat itself still stands**, for a different reason:
  what silicon has demonstrated is CORRECTNESS, not timing. No admissible cycle number
  exists from those runs, so these rows remain an estimate. Do not read the correctness
  result as a performance measurement.)*
- **CPI is workload-dependent**, 2.01–3.15 even across five small kernels. Using ≈2 is
  the conservative choice *within* the measured range; quoting 3.15 would halve the
  overhead again but is not defensible.
- **None of the five kernels chases pointers**, and SQLite does heavily. Pointer-chasing
  code typically has *higher* CPI (cache misses), which would push the estimate lower
  still — so ≈2 remains conservative for SQLite specifically.
- `cycles = instructions × CPI` is a definition, not a model; it is exact for whatever
  CPI the program actually exhibits. All the uncertainty is in *which* CPI to use.

---

## 4b. SQLite in the SILICON config — QEMU, 2026-07-28 (NEW)

SQLite had **never been compiled for the silicon ABI** before this date; the paper's
own text still says "SQLite has not run on the board." *(As of 2026-08-20 that sentence in
the paper is stale and needs the project lead's attention: SQLite has now run on the board
and passes its correctness workload. Flagged here rather than edited — `capstone/paper/` is
not ours to change.)* Both halves now run under QEMU
in the full silicon configuration (`-capstone-gp-captable` + gp-free call/ret +
shrink off + `-fno-jump-tables`, one module, descriptor-driven entry glue):

| | result |
|---|---|
| existence proof (CREATE/INSERT/SELECT) | all five markers: `alpha=11`, `beta=22`, `gamma=33`, `__CAPSTONE_SQLITE_EXTENDED_PASSED__`, `__CAPSTONE_SQLITE_MEMORY_PASSED__` |
| boundary workload | `rows=200 borrows=400 scan_instrs=790,003` → **1,975 instructions per borrow** |

Build shape, for the record: `.text` 1,308,416 B, globals offset `0x140000`,
**1,059 globals each behind its own bounded capability** (`ldc-gp` = 583 sites),
`cjalr` = 0, exactly one `.capstone_gp_table` header (i.e. no multi-TU index
collision). memsys5 arena reduced 1 MiB → 256 KiB because under gp-captable every
global's storage is carved from `dom_data` and is therefore charged against the
domain's stack budget, not just image space.

**Comparison, not replacement.** The previously reported ~2,863 instructions/borrow
came from the NON-silicon build (shrink on, gp-free off). The silicon figure is
**lower**, which is the expected direction: `-capstone-shrink-globals=false` removes
the per-access narrowing sequence. Do not present 1,975 as a correction of 2,863 —
they are different configurations, and the honest statement is that the boundary cost
is ~2,000 instructions/borrow in the configuration the silicon run uses.

**Still QEMU, not silicon.** This is the S5 gate of `plans/sqlite-on-silicon-scoping.md`,
not a board measurement. What remains before a board number: R-3's `fence.i` fix (each
run otherwise costs a full power-cycle plus a ~2 min firmware reload), and baking the
1.4 MB domain into the rootfs — UART transfer is ruled out by measurement at >= 63 min.

## 4c. SQLite ON THE BOARD — delivery works, the domain does not complete (2026-07-29)

First attempt to run SQLite on the FPGA. **Delivery is solved; execution is not.**

What worked, on real hardware:
- SQLite ships **inside the buildroot initramfs** and arrives with the firmware over
  JTAG — `ls /test-domains/` on the booted board lists `sqlite_silicon.dom`
  (1,623,008 B) with **no transfer step at all**. This is the route the board owner
  described, and it is now built end to end (17.5 MB `fw_payload`, FDT embedded,
  first 64 bytes matching the known-good firmware).
- The host loader parses the image and computes **`Globals offset = 0x140000`**
  correctly on silicon — so the C-12 plumbing works on hardware, not just QEMU.

What did not: after `Loadable size = 1389480` the domain produces nothing and the run
times out. No fault line, no output.

**Most likely cause, and it is a step that was skipped rather than a new unknown.**
The plan (`plans/sqlite-on-silicon-scoping.md`, S7) says to climb the code window with
a trivial rung first: 32 KiB → 256 KiB → 1 MiB → full size. C-5 is validated on
silicon only to **32 KiB**, and SQLite jumps straight to a **1.3 MB PCC** — a 40×
extrapolation, on a platform with documented layout sensitivity. Going straight to the
top was my shortcut and this is the predicted way for it to fail.

Second candidate, not yet excluded: on the caplifive-system monitor
`capstone_error(code)` is `#define ... while(1);` — the code is discarded and the
monitor **spins silently**. A blob-does-not-fit would therefore look identical to a
domain hang. The QEMU monitor prints; this one does not. Making them agree is cheap
and would have distinguished these two on the first run.

**Next, in order:** (1) give the FPGA monitor a real `capstone_error` so failures are
distinguishable; (2) climb the window with a trivial rung at 256 KiB and 1 MiB; (3)
re-run SQLite. Nothing here suggests the ABI work is wrong — every piece of it is green
under QEMU and the offset demonstrably reaches the monitor on silicon.

## 4e. SQLite RUNS ON THE BOARD — the basic workload completes, ~77% of the time (2026-08-14)

**This supersedes §4c's "the domain does not complete", which was written 2026-07-29 and is kept
above only as history.** SQLite executes in a pure-capability domain on the FPGA and returns
correct results.

Bitstream `caplifive_12august.bit`. Binary `G6.dom` (sha256 `f93a9188a9a4433c…`), **not rebuilt
between boots**, verified present in the initramfs by hashing the cpio members.

**Both S-06 workarounds are ON, confirmed from the binary rather than from a build log** (the log
did not survive a `/tmp` reset, and the manifest records names, not flags):

* `BEEBS_LDC_HIGH_HALF_FIXUP` — `memcpy` contains the fixup's source shape verbatim: the plain
  two-half copy loop (`sd zero` init, `bltu a1, a0` against 1, `slli 3` index, plain `sd`), then
  `ldc` of the granule, `lcc … 0x1`, compare against literal `7`, and a conditional `stc`. That is
  `BEEBS_CHUNK_COPY`'s guarded arm and nothing else produces it.
* `-capstone-guard-cap-granule-copies` — 511 `lcc` instructions in the image, of which exactly 1 is
  in `memcpy` (the fixup's). The other 510 are the compiler pass.

See `ref/S06-WORKAROUNDS-TO-REVERT.md`; the revert acceptance gates depend on which of these was
live, which is why it is established here from the artifact.

**Basic workload** = CREATE TABLE / three INSERTs / SELECT returning all three rows / finalize.
When it completes it returns `obs=0x5A6E0603` and prints `alpha 11`, `beta 22`, `gamma 33` — the
correct rows, byte-identical across every passing run.

| | genuine executions | completed | wedged |
|---|---|---|---|
| measured 2026-08-14, three boots + prior record | 13 | 10 | 3 |

**Completion rate ≈ 10/13 ≈ 77%.** Method: each boot ran a control domain followed by eight
repetitions of the same binary; all three controls passed, so no boot is void. Two R-16 entry
stalls are excluded from both numerator and denominator, an image that never entered being no
evidence about the code in it. Each boot stops at its first failure, so these are censored
run-lengths rather than 24 independent trials.

**The failures are one silicon defect, S-07, at one instruction.** All three wedges landed at
`output_text+0xdc` with mcause 25 (UNEXPECTED_OPERAND — a capability read back from memory arrives
untagged), from two different physical placements of the domain. `output_text` is our own domain
harness (`sqlite_boundary_cost_domain.c:48`), not SQLite: the fault is in the code that writes
result rows out through the shared region, not in the database engine.

**The full (extended) workload does not complete** — it wedges in `sqlite3DbMallocRawNN`, also
S-07, also mcause 25.

### What may and may not be claimed from this

- **May**: SQLite runs in a Capstone pure-capability domain on real silicon and produces correct
  results; the remaining failures are an identified hardware defect with a reproducer package
  (`tests/fpga-repros/S07-capability-untagged-on-reload/`), not an unknown.
- **May NOT**: that SQLite runs *reliably* on this silicon, or any timing number taken from these
  runs — cycle counts were not the object of this measurement and the S-06 workarounds add
  +33660 bytes of `.text` plus a branch per granule, so any performance figure from this binary
  measures the workaround as much as the workload.
- **Framing is the project lead's call.** The honest statements are "the basic workload completes,
  with p(failure) ≈ 23% per run, from one identified silicon defect" and "SQLite does not yet run
  reliably on silicon". Both are true; which belongs in the paper is not a lane's decision.

Full trail: `history/14-08-2026_18-30-00_s07-wedge-rate-and-fault-site.md`.

## 5. What is NOT established — read before citing anything above

- **PARTLY SUPERSEDED 2026-07-28 — read the correction first.** What follows was written when
  four rungs were unmeasured and all four fit the register-indexed-load shape. Since then
  **R-6 (`beebs_janne`) and R-9 (`beebs_ns`) hang although neither writes the object it
  indexes**, so R-1's shape is absent and cannot be the explanation for them. R-1 remains
  well-supported for the rungs it does describe, and the reproducer below is unaffected. But
  **"the mechanism is now known" is too strong as a blanket statement about non-measured
  rungs**, and the paper's corresponding paragraph was reworded on 2026-07-28. Treat the
  paragraph below as "the mechanism for the R-1 class", not "the mechanism, full stop".
- **THE MECHANISM FOR THE R-1 CLASS (2026-07-27).** Those rungs fail because of a
  characterised **hardware** fault: *a load whose address arrives through a register — a
  register-carried capability or a register-computed offset — does not observe pending stores to
  other addresses.* Isolated by a minimal failing case with controls on both sides: a register
  index alone is correct, a second store alone is correct, together they fail; store ordering and
  index arithmetic are irrelevant; it reproduces across boots. It is not loop-specific (a single
  such load returned 0 where 5 had just been stored). **Seven mitigations were tried and all
  failed** — fence before the load, fence after every store, register hoisting, making the other
  store register-indexed, 64 B cache-line separation, constant-offset pointer walk, both accesses
  via pointers — so there is **no general software workaround**: a dynamic array index cannot
  have a compile-time-constant base. QEMU executes every probe correctly.
  This explains the 3-pass/4-fail split exactly, including `rv8_primes`, whose passing had
  refuted several earlier theories: its inner loop touches one location per iteration, so a
  second store is never pending, while `matmult_int` and `coremark_matrix` do
  `C[i*N+j] += A[…]*B[…]` — register-indexed loads plus a store elsewhere.
  **For the paper this converts "an unexplained divergence" into "a documented hardware
  limitation", which is a citable claim.** Trail:
  `history/27-07-2026_17-05-00_RESULTS-culprit-found-register-indexed-load-misses-pending-stores.md`.
- **STALE COUNT — now eight measured, not three (2026-07-28).** The paragraph below dates from
  when three rows existed and predicted it would "stay three". It did not: the bare-metal
  baseline (I-2) plus rungs `cover`, `aha_mont64`, `bs`, `cnt`, `recursion` took it to eight.
  Kept for provenance because its per-rung failure detail is still accurate and still the best
  record of what was tried. `beebs_crc32` and
  `beebs_insertsort` were made *buildable* at −O1/−O2 on 2026-07-27 and are QEMU-correct, but
  when measured on the board **both failed**: crc32 hangs, insertsort returns a wrong value with
  only 560 retired instructions (the compute never ran). Both were already wrong on silicon at
  −O0, so this is the same divergence, not a new fault. `matmult_int` and
  `coremark_matrix` produce no
  result at ANY reachable configuration: they transfer cleanly, then the `cscall`
  hangs (matmult at −O1 and −O2; coremark at −Os and at −O0 with a 32 KiB window).
  It is not `-Os` codegen (coremark hangs at −O0), not code size (coremark hangs at
  1,988 B of text, smaller than rungs that pass), and no instruction is present in
  every hanging build and absent from every passing one. Global count and `.bss` size
  do not discriminate either (`rv8_primes` has the largest `.bss`, 12,512 B, and
  passes; every hanging rung is under 800 B).
  **The hang is INSIDE THE COMPUTE, not at domain entry** — established 2026-07-26 by
  `LADDER_INSTR_MODE=7`, which runs the whole entry path but branches over the compute:
  both hanging rungs then complete a full domain round-trip on silicon, first attempt.
  An earlier version of this document called it "a domain-entry fault"; that was
  inferred from the failure of three compiler-side hypotheses, which does not localize a
  layer, and it is **retracted**. Mechanism inside the compute is still unknown; the
  leading hypothesis is the known miscompute corrupting a **loop bound** rather than a
  checksum (`matmult_int` miscomputes at −O0 and hangs at −O1). Trail:
  `history/26-07-2026_23-56-07_the-hang-is-in-the-compute-not-at-domain-entry.md`.
  `beebs_crc32` and `beebs_insertsort` **no longer fail to build** (2026-07-27): the former was
  an optimizer/large-RO-delivery interaction, not a compiler bug (−O1+ constant-folds its
  runtime-generated CRC table into a 2048 B private constant the cap-table glue cannot deliver);
  the latter was CodeGenPrepare zero-extending a negative address offset into the 128-bit pointer
  carrier, plus an i128 ISel gap. Both build and pass the QEMU parity leg at −O0/−O1/−O2, so the
  measured set nevertheless stays at **three** — see
  `history/27-07-2026_15-48-02_RESULTS-the-two-newly-buildable-rungs-fail-on-silicon-too.md`.
  So 3 pass / 4 fail, and the four failures are one family: each either hangs or returns a value
  whose instruction count proves the compute never ran. No compiler-side property separates the
  two groups. Trail:
  `history/27-07-2026_12-59-35_three-codegen-fixes-unblock-two-ladder-rungs-and-rv8-at-O1.md`.
  **The loop-exit ("fragile `bne`") hypothesis is REFUTED on silicon (2026-07-27).** It
  was observed statically that `matmult_int` at −O1 emits 8 conditional branches, **all
  `bne`**, while the same source at −O0 emits 8, **all `blt`** — suggesting the hang and
  the miscompute were one fault whose symptom the branch kind selected (`bne` exits on
  exact equality and can be overshot; `blt` cannot). **Board test #65 killed it:** a −O1
  build with ordered exits forced (verified 0 fragile / 8 ordered, QEMU-correct through
  the same controller) **still hangs, identically.** The codegen split is real but is a
  correlate, not the mechanism. Do not repeat the "one fault, two symptoms" framing.
  **What #66 DID establish:** for `coremark_matrix`, the hang is inside
  **`core_init_matrix`**. Bisecting against mode 7 at the same −O0 @32 KiB config —
  entry-only RETURNS, entry + `core_init_matrix` HANGS, everything HANGS — narrows it
  from the whole benchmark to one ~40-line function. Two candidates remain inside it:
  the dimension loop `while (j < blksize) { j = i*i*2*4; }` (`bgeu` `0x10428` / `mulw`
  `0x10444`), and the N×N seeding loop doing `seed = ((order*seed) % 65536)` per element
  through the gp-delivered block cap. Not yet separated.
  **RESOLVED for coremark_matrix's FIRST fault (2026-07-27, board #67a-#67f): a `delin`
  executed in domain code wedges the RTL.** Bisected one instruction at a time, every build
  QEMU-correct through the identical controller: while-loop only RETURNS 9; **+ one `delin`
  HANGS**; the same image with `addi x0,x0,0` in the `delin`'s place (same position, same 4
  bytes, same register plumbing) **RETURNS 9**. Layout is controlled out -- mandatory, since
  4 added instructions previously flipped a passing rung. It is NOT "delin is unimplemented":
  the glue delins several caps in every domain and passing rungs work. The operand differs --
  the glue delins a cap *fresh from `split`*, domain code delins one *`ldc`-loaded from the
  cap-table*, which the glue already delin'd before `stc`, so on a type-preserving machine it
  is NONLIN->NONLIN -- exactly the case our QEMU fork was patched (`f4d416c265`) to treat as
  idempotent "rather than faulting". Caveat: instrumented QEMU reports that operand as LIN, so
  QEMU and the glue disagree about capability type after `stc`->`ldc`; which side is right is
  a board-owner question. **Removing the delin is safe but insufficient** -- the derivation it
  guarded works without it and QEMU still yields 14343, but the full rung still hangs, so there
  are **>=2 independent faults**; fault 2 lies in the seeding loop or later. `matmult_int`
  contains **no delin at all**, so this does not explain it. A minimal two-instruction silicon
  repro now exists. Trail:
  `history/27-07-2026_04-33-58_RESULTS-delin-wedges-the-RTL-controlled-and-second-fault-isolated.md`.
  Also corrected there: the "no discriminating instruction" sweep had been run with the
  Capstone-triple disassembler, which prints every M-extension op as `<unknown>`; re-run
  with `--triple=riscv64 --mattr=+m` the conclusion **stands** (`beebs_prime` passes
  with `mul`+`remu`), and the blind spot was only 2% of instructions, uniform across
  binaries. Trail:
  `history/27-07-2026_00-28-51_loop-exit-condition-splits-hang-from-miscompute.md`.
- **The pointer-chasing axis is missing entirely.** No measured kernel chases
  pointers, yet capabilities are 16 B against an 8-byte pointer, so linked structures
  double memory traffic — historically where capability machines hurt most. The set
  therefore likely **understates** overhead. Say so rather than implying coverage.
- **A passing rung is not stable ground — shown by controlled A/B.** Two builds of
  the same rung differing only in `domain_main`: *with* the minstret instrumentation
  it returns 1087631800 (wrong, and deterministic across two sessions); *without* it,
  582955588 = the oracle. Four instructions, none inside the computation. So the
  earlier "scalar rungs pass, array rungs fail" split is too strong — the scalar
  rungs passed *for that exact codegen*, not because scalar code is immune.
- **The domain uses the gp-captable *silicon workaround* config** (shrink off,
  `-fno-jump-tables`, gp cap-table), chosen for this RTL's constraints, not what a
  tuned Capstone ABI would emit. §2's figure plausibly **overstates** pervasive
  spatial safety. Do not present it as canonical.
- **Reproducibility: 0.05% on one rung.** Un-instrumented `beebs_prime` measured in
  two independent sessions a day apart, with a full power-cycle and firmware reload
  between: 47,804 (25-07) vs 47,780 (26-07), **-24 cycles / -0.05%**. That is one
  repeat, not a distribution, but the vehicle is stable.
- **Otherwise no error bars.** One measurement per condition. Interrupts land inside the
  bracket and cost ~16,000 cycles when they do, so **any benchmark under ~100k
  cycles is unreliable in a single pass** — that is 5 of the 7 rungs. The fix is
  to scale the kernels' iteration counts so each runs ≥1M cycles.
- **`coremark_matrix` at 56k cycles is a micro-slice, not CoreMark.** Real CoreMark
  runs ≥10 s precisely to swamp this noise. Do not call it CoreMark without scaling.
- **A region word gets silently corrupted.** `rv8_primes` returned the *correct*
  result while a word of its shared region held a stray DRAM address. The passing
  rungs were clean only where anyone looked.

---

## 6. Already in the draft, unchanged

- CHERI comparison (`tab:perftree`): CHERI-RISC-V purecap spatial 10,095 instr;
  async 19,281 (1.9×); eager 16.8 M (1,661×); ours +5 instructions, O(1).
  QEMU dynamic-instruction proxy, both vehicles.
- Compatibility: SQLite (open, CREATE/INSERT/SELECT, transactions, secondary index,
  prepared statements, UPDATE/DELETE, aggregates, sorter, JOIN, GROUP BY, string
  functions) plus CoreMark, the RV8 suite and 82 BEEBS kernels execute as
  pure-capability domains returning correct results. **QEMU-backed**, not silicon.

## §4d — R-12 CONFIRMED ON SILICON: the revocation-node pool wraps under SQLite (2026-07-31)

First hardware observation of the rev-node allocator overflow. Until now R-12 was predicted
from the RTL and never measured.

Method: run the SQLite domain on the board until it wedges, then read the allocator state
off the debug-LED mux WITHOUT resetting (a reset clears it). The mux is selected by the
board switches -- `debug_byte_sel = switches[7:5]`, `debug_reg_sel = switches[4:0]`
(cva6.sv:874-877); the rev-node registers are direct 8-bit assignments in the `debug_reg_sel`
case (cva6.sv:1184-1186), so only the low five switches matter.

    rev_node_head[7:0]                 switches 249  ->  0x4a  = 74
    {overflow, 5'b0, head[9:8]}        switches 250  ->  0x80  -> overflow = 1, head[9:8] = 0
    rev_node_serving_idx[7:0]          switches 251  ->  0x00
    stall flags                        switches 225  ->  0x84  -> stall_issue = 1

**overflow = 1, and head = 74.** The allocator's head is 10 bits initialised to 3
(capstone_rev_node.anvil:160,168) and bumped once per `split`/`mrev`. A final head of 74
after a wrap means 1095 allocations: SQLite's 1059 per-global carves, the cap-table split,
and ~35 for the monitor's create_domain / two create_regions / two map_regions / share. The
usable pool is 1021 (1024 minus the head's initial 3), so it wrapped by 74 and reused live
node ids.

Consequence, and why the failure has no trap: every `stc` blocks on a revocation-node query
with no timeout (capstone_dyn_unit.anvil:395-404, `recv rev_node_ep.query_res` with no abort
path), and id reuse can splice a node into the `next` chain twice. REVOKE_NODE
(capstone_rev_node.anvil:13-32) has no visit bound and no cycle detection, so it walks
forever, never re-enters IDLE_STAGE, and no later query is answered. The core stalls at
issue rather than faulting -- consistent with `stall_issue = 1` and a non-advancing
`serving_idx`, and with the board showing SHA5 then silence.

The overflow flag reaches only a debug LED: there is no CSR, no interrupt, and no watchdog
anywhere in the design (grep of core/ and corev_apu/ finds only testbench timeouts). So on
this silicon the condition is invisible to software by construction.

Provenance: the domain measured here is byte-identical to the one that passes end-to-end
under QEMU in the silicon config (__CAPSTONE_SQLITE_SILICON_PASSED__), hash-verified on the
board before execution (sqlite_silicon.dom 8e1cb920..., sqlite_host.user 052286d2...). No
diagnostic clamp and no feature trim. This is a silicon-only divergence.

Scope: this bounds any domain to ~1021 capability carves, i.e. ~1021 globals with one
capability per object. It is a property of the prototype board, not of the Capstone design.

---

## §4f — SQLite passes SQLLogicTest in a capability domain: 10,807 records, ZERO divergences (QEMU, 2026-08-21)

**READ THE SCOPE FIRST: this is QEMU, not silicon.** The board attempt is §4g below. Nothing
here is a silicon result and none of it should be cited as one.

### What was measured, and why it is a DIFFERENCE rather than a rate

`benchmarks/sqlite/slt/slt_runner.h` is a SQLLogicTest runner that compiles **unchanged** for
the host and for a capability domain, and `slt_native.c` links it against the **same** SQLite
3.53.3 amalgamation with the **same** semantic build configuration. The result is the
difference between the two sides.

That design is not tidiness. An absolute pass rate is contaminated by corpus-versus-engine
artifacts with nothing to do with capabilities, and this corpus contains several — one
evidence file produces eleven on any machine. With one runner they appear identically on both
sides and cancel. **It also caught a live instance during bring-up:** the domain build carries
`-DSQLITE_OMIT_FLOATING_POINT=1`, under which a decimal point is a syntax error, and the first
domain run failed five statements on `VALUES(3,'ccc',1.5)`. An ordinary configuration
difference was presenting as a capability defect.

### Result — every field of every summary EQUAL between domain and native

| file | records | queries | verdict |
|---|---|---|---|
| `negative-control.test` | 21 | 10 | identical, **including 2 stmt / 4 query deliberate failures, 2 skips, 1 parse error** |
| `select1.test` | 1031 | 1000 | identical, 0 failures |
| `select2.test` | 1031 | 1000 | identical, 0 failures |
| `select3.test` | 3351 | 3320 | identical, 0 failures |
| `select4.test` | 3857 | 2617 | identical, 0 failures, 215 not compared: 184 for size and 31 empty results (correction below) |
| `select5.test` | 1436 | 732 | identical, 0 failures (needs a 2 MiB arena — see below) |
| `evidence/slt_lang_aggfunc.test` | 80 | 67 | identical, including 11 shared corpus artifacts |
| **total** | **10,807** | **8,746** | **zero divergences** |

**Correction (2026-09-30): 31 of select4's 215 skipped records were not large, they were empty.**
Each was a `valuesort` query with no rows. The runner asked `sqlite3_malloc64(0)` for the sort,
which returns NULL by definition, read that as an allocation failure, and counted the record as
skipped for size. Both sides run the same runner, so the verdict stands (identical, zero
divergences), but those 31 records were never compared. With the fixed runner (branch
`slt-runner-empty-valuesort`) the native baseline at the same cap gives select4 2648 passing
queries and 184 skipped for size, all rowsort; the other six files are unchanged. The
negative-control fixture has two more arms since (23 records), one for each side of the fix.

**7,393 of the query records state their expectation as an MD5 of the entire result set**, so
this is agreement over hashed full result sets, not over scalars.

**The negative-control row is the load-bearing one.** Six of its arms are wrong on purpose and
two more must be skipped rather than passed; the domain reproduces every one. Without it,
"zero failures" everywhere else would be equally consistent with a comparator that cannot fail.

### What this licenses, and what it does not

**Supported:** *"SQLite 3.53.3 executes 10,807 SQLLogicTest records inside a pure-capability
domain and produces results identical to the same SQLite built natively with the same
configuration, including MD5 hashes of full result sets, with zero divergences."*

**NOT supported — do not let any of these be dropped:**
* **QEMU, not silicon.**
* **A subset** — 7 files of 622.
* **17 features omitted**, floating point among them, so the R column type is never compared.
* **Result sets above 4096 values are not compared** — 215 records, all rowsort.
* **Arena-dependent:** `select1`/`select2`/the negative control fit the silicon 256 KiB arena;
  `select4` needs 1 MiB and `select5` 2 MiB. Below that they report a clean `oom` bucket, which
  is counted separately and never as a pass.

### One defect found and NOT attributed

At a 1 MiB arena `select5` faults on a `cincoffset` with an untagged operand at image VA
`0x644d4` inside **`sqlite3VdbeExec`** — SQLite's own interpreter, not the runner. The operand
is an all-zero word (`val=0x0`) loaded by the preceding `ldc`, which **excludes** both the S-07
tag-strip family and the linear move-out family. A poisoned-arena arm returned `0x0` rather
than `0xa5…`, so something wrote the zero rather than leaving it uninitialised. Whether an
allocation failed or a stray plain store zeroed a live capability slot is **open**; an earlier
"allocation failure" root cause was recorded and retracted the same day after audit. Full trail
in `plans/sqlite-regression-suite-proposal.md`.

---

## §4g — THE ALLOCATOR MATRIX: what each of SQLite's allocators costs under capabilities (QEMU, 2026-09-11)

**These are QEMU `-icount` instruction counts, NOT silicon cycles.** They are in this document
because they are the first numbers that exist for the question at all, and because one of them
cross-checks the silicon record — but the silicon run is still owed, and CPI is the term that
separates them (native CPI for `main` is 3.769 in §7k, so cycles and instructions part company badly
on hardware). Read the CONFIGURATION block before placing any of these beside a §7 row.

`main --size 1`, one image per cell, capability arms through `run-speedtest1-measure.sh` and native
arms as the matched `speedtest1_baseline` **warm** pass in the same emulator under the same
`-icount shift=0`.

| | native | capability | ABI ratio |
|---|---:|---:|---:|
| memsys5 alone | 539,412,660 | 685,213,794 | **1.2703** |
| lookaside over memsys5 | 529,112,120 | 670,803,165 | **1.2678** |
| Sublet (both allocators) | — *empty by construction* | 698,224,832 | — |

The sixth cell cannot exist: every primitive in `sublet.h` is opcode `0x5b`, which does not exist on
rv64imac. A revocable sub-lease has no meaning without capabilities.

**What the matrix says.**

- **The capability ABI costs ~1.27x and that is essentially allocator-INDEPENDENT** — 1.2703 against
  1.2678, a difference of 0.0025. Whatever the ABI is charging for, it does not scale with the
  allocation rate at this size. Nobody had measured this; it was reasonable to expect the overhead
  to track allocator traffic, and it does not.
- **Lookaside is ~2 % FASTER on both targets** (−1.91 % native, −2.10 % capability), which is the
  first cycle-level evidence either way. The whole recorded silicon corpus was taken with it OFF,
  by accident of a text harvest — so every §7 figure sits on the slightly slower side of this.
- **Sublet costs +4.09 % against the arm it actually replaces** (capability + lookaside, same
  target, same ABI). That is the price of temporal safety in the allocator: a `revoke` per free, an
  `mrev`+`delin` per hand-out, and a write-through of the block on reclaim.
- Composed end to end, Sublet against the unprotected native build is **+31.96 %** — but that
  bundles the ABI, the allocator rewrite and the revocation traffic, and the decomposition above is
  what separates them.

**CROSS-CHECK, and it is the reason to trust the apparatus rather than just the arithmetic.** The
measured ABI ratio for `memsys5`, 1.2703, agrees with §7k's independently recorded
*"instr ratio (predicted)"* for `main` — **1.270** — to **0.02 %**. That figure was derived on
silicon, from different arms, on a different day, by a different route.

**What these numbers are not.** Instruction counts, not cycles. Size 1 only. The Sublet cell reports
`split=8484 mrev=41115 delin=32638 revoke=41115 init=8477` — `init` non-zero beside a non-zero
`revoke`, so the reclaim genuinely executed rather than being skipped; on the currently flashed
silicon it would read `init = 0` and the cost would be understated by the whole write-through
(R-30/R-31). **A silicon Sublet number is not available until that bitstream is flashed**, and the
rev-node budget pins that cell to `--size 1` regardless: 43,407 nodes measured against 65,532
available, 66 % used.


### §4g.1 — THE FIVE IMAGES ARE BUILT AND THE CAPABILITY ARMS ARE QEMU-VALIDATED (2026-09-12, `--size 1`)

Staged so that the moment the R-30/R-31 flash lands, the board work is three boots and no builds.
Every arm below is `--testset main --size 1 --verify`, `-icount shift=0`.

| cell | | allocator | lookaside | image sha256 (16) | `HEAP` | QEMU cycles |
|---|---|---|---|---:|---:|---:|
| ① | native | memsys5 | off | `f4cf7caed144d952` | 2,097,152 | 545,623,496 |
| ② | native | memsys5 + lookaside | **on** | `24cb59fa7dbfb8fb` | 2,097,152 | 535,335,376 |
| ④ | domain | memsys5 | off | `2f4e6b73b85b569e` | 2,097,152 | 692,983,497 |
| ⑤ | domain | memsys5 + lookaside | **on** | `ccb73bc08db39990` | 2,097,152 | 678,572,868 |
| ⑥ | domain | Sublet (both, + discipline) | **on** | `ceeded2533a74bce` | **910,008** | 690,505,703 |
| ⑥′ | domain | Sublet, lookaside forced off — **control** | off | `5f5045dbe075d458` | **910,008** | 705,994,514 |
| ⑤ᴳ | domain | ⑤ rebuilt at ⑥'s heap — **does not complete** | on | `7cc434e807570136` | 910,008 | fault, cause 24 |

**READ THE `HEAP` COLUMN BEFORE ANY RATIO ACROSS IT.** ④/⑤ share a geometry and may be compared
directly; ⑥/⑥′ share one and may be compared directly. **⑥ against ⑤ does not**, and the ⑤ᴳ row is
the evidence that it cannot be made to.

**Post-#14 re-measurement of the pair (2.1, 2026-09-14).** ④ rebuilt on the #14 (S-14 spill fix)
toolchain with the recovered recipe — `run-speedtest1-measure.sh` defaults (memsys5, lookaside
`0,0`), `SPEEDTEST1_HEAP=2097152`, and `SPEEDTEST1_STACK=385024` so it loads under the #3 module's
one-region rule (declares 2,701,904 = the same 2,316,880 of data + the smaller stack figure; LOAD
headers identical to the archived ④; the knob is diagnostics-only) — image `6cf8edf637f72063`:
`112006 38bb59fd`, `HEAP 2097152 DROPPED 0 RC 0`, **692,983,497 — identical to the archived ④ to
the instruction** (pre-registered: identical within icount jitter; the 17 changed instructions all
sit in `__capstone_cap_init`, which runs once, and 13 of them are 1:1 width swaps). The ① environment
control — the ARCHIVED native binary `f4cf7caed144d952`, same arguments, today's rootfs, module and
QEMU pin — hashes to the oracle and reads `BASELINE-WARM CYCLES 545,617,503`, **5,993 below the
archived 545,623,496 (1.1e-5)**; the inner `SPEEDTEST1-CYCLES` moved by the same 5,993, so the
difference is inside the run (kernel activity under a native process), not in the wrapper. The
pre-registration said ~1e-7, which is §7l's size-20 two-run figure (1,847 instructions absolute on
14.15 G); on a 545 M count the same absolute noise is 1e-5, and the domain arm — which runs under
the monitor with no kernel interleaving — reproduces to zero. Both figures are far inside the 0.17 pp
the matrix ratios are quoted to. Reconciled while at it: the ① row's 545,623,496 is the outer
`BASELINE-WARM CYCLES` of the archived run and the 545,609,572 in the same log is speedtest1's inner
`SPEEDTEST1-CYCLES` (13,924 apart, the warm wrapper's own work); one run, two counters.

**The #3-module rows (2026-09-14, QEMU `-icount`, the same rootfs and pin as the post-#14 re-measurement above).**
Under the #3 module the region allocator rounds a non-representable request up (R-33), so the Sublet
cells' 1,419,584-byte arena is created at 1,421,312 and their `HEAP` reads **911104**, not 910,008;
the tables region (1,750,285) is rounded to 1,751,040 the same way. The archived images, byte for
byte, on this module:

| cell | image | `HEAP` | QEMU cycles, #3 module | archived (pre-rounding) | Δ |
|---|---|---:|---:|---:|---:|
| ⑥ Sublet, lookaside on | `ceeded2533a74bce` | 911,104 | **690,051,663** | 690,505,703 | −0.066 % |
| ⑥′ Sublet, lookaside off (control) | `5f5045dbe075d458` | 911,104 | **705,997,303** | 705,994,514 | +0.0004 % |
| ⑤ memsys5, lookaside on, stack declaration 385,024 | `e6ee5255c896aa21` | 2,097,152 | **678,572,868** | 678,572,868 | 0 |
| ② native, lookaside on (rebuilt, same recipe) | `d95dd98c0de73c68` | 2,097,152 | **535,283,834** | 535,335,376 | −0.0096 % |

⑥'s `sublet:` counters moved with the geometry — `split=5481 mrev=37874 delin=32565 revoke=37874
init=5309` against the archived 5508/37899/32565/37899/5334 — and ⑥′'s are 8610/41243/32638/41243/8605.
**The measure script rebuilt ⑥ and ⑥′ byte-identical to the archived images on the #14 toolchain**
(the S-14 spill fix changes nothing in these programs, as it changed nothing in ④), which is what
makes their QEMU pass records legitimate for a board boot. ⑤ needed only the diagnostics-only stack
declaration to load under the one-region rule and counts the archived value to the instruction. The
lookaside instrument, re-proven on these binaries in separate `--stats` runs: ⑥ `Successful
lookasides: 25010`, the rebuilt ② `25122` (the archived ②'s value). ⑥/⑤ on this module is
**1.0169** (was 1.0176) — still a two-geometry comparison, labelled "configuration" as before.

*The lookaside-ON arms of sw64's image family (for the size-20 pair, Boot D):* domain
`90ef29431abdbdee` (sw64's recipe + `SQLITE_DEFAULT_LOOKASIDE=1200,40`, host 2af56927): size 1
682,301,888 at `111130 1e792c9d`, size 20 **17,544,109,561** at `3807866 2738af78`, `HEAP 134217728
DROPPED 0 RC 0`, both with pass records; native `78e523cb05cbb91f` (sw64's baseline recipe +
lookaside): size 1 538,409,766, size 20 **14,003,848,190**, same oracles. Instruction ratio at size
20 with lookaside ON on both arms: **1.2528** (OFF/OFF was 1.2547, §7l); lookaside saves 1.04 % of
native instructions and 1.19 % of the domain's at this size.

The native rows are `speedtest1_baseline warm` — the **warm** subcommand, which the source names as
the denominator, not `run`. Their `sqlite_heap` is 2,097,152 bytes, read with `llvm-nm -S` and equal
to ④/⑤'s `HEAP`, so the two ABI ratios below are geometry-matched.

**THE LOOKASIDE INSTRUMENT IS PROVEN IN BOTH DIRECTIONS, on the same binaries, in a separate
`--stats` run kept apart from the measurement so the extra output cannot perturb it:**

    ② Successful lookasides: 25122      <- fires
    ① Successful lookasides: 0          <- and returns zero when it should

That is the positive *and* the negative control the CLEAN-result rule asks for, and it is what
licenses calling ② a lookaside arm at all — the hash differing from ① proves only that the define
reached the build, never that the pool is enabled at run time.

#### The capability-ABI cost is ~27 %, and it is very nearly the same under both allocators

| ratio | | value |
|---|---|---:|
| ④/① | memsys5, domain over native | **1.2701** |
| ⑤/② | lookaside, domain over native | **1.2676** |

**That the two agree to 0.25 pp is the result, not a null.** The plan asked whether the ABI cost
differs by allocator; on this evidence it barely does, so the capability overhead and the allocator
choice compose rather than interact. Under `-icount` these counts are deterministic, so 0.25 pp is a
real difference and not run-to-run spread — it is simply a small one. The PRECISION bands below
(0.027 pp / 0.171 pp) govern *board* readings and do not apply to these.

Both are instruction counts, not board cycles. The silicon ratio will differ — this core's measured
CPI spans 1.13 to 6.44 — and §7k's board pair ratio of 1.220 is the quantity to compare against once
the flash lands, not these.

**⑤ CARRIES ITS OWN POSITIVE CONTROL, and it validates a script change as well as the arm.** Its
image is hash-identical to `ccb73bc08db39990`, the image independently verified by *running* it —
`Successful lookasides: 25010`. That matters twice over: it confirms ⑤ is genuinely a lookaside arm,
and it confirms the new `SQLITE_LOOKASIDE` route through this runner reproduces the old hand-set
`DOMAIN_EXTRA_DEFS` image exactly. ④'s differing hash shows the define changes the build at all.

**A DEFECT FOUND AND FIXED IN THE SIXTH CELL: the runner would have built it lookaside-OFF while its
own comment said ON.** Stated as latent rather than observed: the only prior ⑥ on record, the 43,407
sweep, was lookaside-ON by the counter identity below, so something outside this runner — a hand-set
`DOMAIN_EXTRA_DEFS` in the operator's shell — supplied it that time. The defect is that the runner
did not, so the next person to run the documented invocation would have got the silent mismatch. Nothing on the `SPEEDTEST1_SUBLET` path set `SQLITE_DEFAULT_LOOKASIDE`, so ⑥ would have
been compared against a lookaside-ON ⑤ — making the one ratio the cell exists to produce, the cost
of the revocation discipline, a **two-variable** comparison, silently. The Sublet patch ports the
lookaside *code*; that is not the same as the pool being *enabled*, and at `0,0` the ported code is
compiled in and never used. Fixed in the runner and negative-tested by ⑥′ below.

**~~THE COST OF THE DISCIPLINE~~ — RETRACTED THE SAME DAY IT WAS WRITTEN, 2026-09-12. ⑥/⑤ = 1.0176
IS NOT THE COST OF THE DISCIPLINE, because the two arms do not share a geometry.** ⑤ runs
`HEAP 2,097,152`; ⑥ reports `HEAP 910,008`, since the Sublet port hands `CONFIG_HEAP` the *tables*
region rather than dom_data. A 2.3× difference in the arena memsys5 sees changes split and
fragmentation behaviour, so 1.76 % is **discipline + geometry** — the same two-variable error fixed
for lookaside two paragraphs above, one level down, and missed because the reading was taken with a
`grep -oE "SPEEDTEST1-CYCLES [0-9]+"` that cut the line before its `HEAP` field.

**THE GEOMETRY CANNOT BE EQUALISED WITH THE HEAP KNOB, AND THAT WAS TESTED RATHER THAN ASSUMED.** ⑤
rebuilt at `SPEEDTEST1_HEAP=910008` (image `7cc434e807570136`) does not complete: it enters and then
halts, `cause = 24, pc = 0x101c23394, badaddr = 0x101570000`, after `SQ: G/enter`. memsys5 alone
needs the documented ≥1.5 MiB for `main --size 1`; ⑥ clears the same workload at an effective 910,008
because lookaside absorbs the small allocations and the Sublet arena is carved differently.

Note this is **not** ⑥ using less memory. ⑥ holds arena 1,419,584 + tables 1,750,285 ≈ 3.17 MB of
host-shared regions against ⑤'s 2,097,152 of dom_data; `HEAP` names only the part memsys5 sees. The
two arms place their allocator arena in different kinds of memory, which is why no single knob
equalises them.

**Heap sweep, 2026-09-14 (QEMU, #14 toolchain, #3 module; lookaside `1200,40`, memsys5 static heap,
stack declaration 385,024 so the image loads under the one-region rule — diagnostics-only, the loaded
bytes do not change):** `SPEEDTEST1_HEAP` 910,008 (`f8a92251ec139724`, the ⑤ᴳ control) FAULTS;
1,048,576 (`8bde09363d2dcf03`) FAULTS; 1,310,720 (`6ca730db4883462a`) FAULTS; **1,572,864
(`e89ad882a93b9e01`) COMPLETES** at the off/off oracle `112006 38bb59fd`, `HEAP 1572864 DROPPED 0
RC 0`, **678,529,384 cycles** — 0.006 % below ⑤'s 678,572,868 at 2 MiB. So memsys5's minimum for
`main --size 1` in the domain is in (1.25, 1.5] MiB, where the native measurement put it (1.5 MiB,
`run-speedtest1-measure.sh` header), and ⑥'s 910,008 cannot be reached by the knob. The three faults
are one fault: `cause = 24, pc = 0x101c23394, badaddr = 0x101570000` at every size, and that pc is
`capstone_stdio_on_exit+0x6c` — the exit handler's DELIBERATE `ldc` through an integer
(`speedtest1_measure.c:340-341`, "rs1 holds an integer, so the capability load raises
UNEXPECTED_CAP_TYPE"), taken after `fatal_error` on memsys5 exhaustion writes the report. **⑤ᴳ's
"fault" is the abort path by design, not a capability defect and not an S-14 case**; the post-#14
rebuild reproduces it exactly, as predicted. ⑥/⑤ stays a two-variable comparison.

**What ⑥/⑤ = 1.0176 may be quoted as:** the end-to-end cost of the Sublet *configuration* against the
lookaside configuration at each one's own working geometry. Not as the cost of the revocation
discipline in isolation. Isolating that needs an arm differing from ⑥ in the discipline alone, which
this pair is not.

Two further caveats apply to it either way. These are `-icount` instruction counts and not board cycles, so the silicon figure will
differ — the reclaim is O(bytes), one store per 16 bytes, and that ratio is CPI-sensitive. And this
number exists on QEMU *because* QEMU implements REVOKE to spec: on pre-flash silicon R-31 returns
LINEAR, the port branches past both the write-through and the `init`, and the discipline's whole
reclaim is skipped. So **1.76 % is the prediction for what the post-flash board should show**, not a
figure the current board could reproduce.

#### The lookaside pool cuts revocation-node pressure by an eighth — a new result, from the control

|  | split | mrev | delin | revoke | init | **nodes** (`split+mrev`) | **of 65,532** |
|---|---:|---:|---:|---:|---:|---:|---:|
| ⑥ lookaside **on** | 5,508 | 37,899 | 32,565 | 37,899 | 5,334 | **43,407** | 66.2 % |
| ⑥′ lookaside **off** | 8,484 | 41,115 | 32,638 | 41,115 | 8,477 | **49,599** | 75.7 % |

Turning the pool off costs **6,192 extra revocation nodes, +14.3 %**, because lookaside absorbs the
small allocations that would otherwise each become their own sub-lease. Against a budget that
*deliberately stalls the core* on exhaustion, that is a safety margin and not a curiosity: 33.8 % of
headroom against 24.3 %.

**IT ALSO RESOLVES WHICH CONFIGURATION THE RECORDED 43,407 BELONGED TO.** ⑥ reproduces the earlier
sweep's counters *exactly* — `split=5,508 mrev=37,899 delin=32,565 revoke=37,899 init=5,334`, every
field. Since ⑥′ shows lookaside-off gives materially different counters, the earlier sweep was
**lookaside-ON**, and the headroom figure carried forward is for the configuration cell ⑥ actually
runs in. That had been an open ambiguity — the note beside it read "my sweep ran the plain arm",
which refers to the `memhook` instrument, not to the pool.

**`init` is non-zero (5,334) on every Sublet arm here, and that is expected on QEMU rather than
evidence about the flash.** QEMU implements REVOKE to spec, so the reclaim runs. The masking
signature to watch for on silicon is the opposite: `init = 0` beside a non-zero `revoke`.

### §4g.2 — BOOT sw59: the first boot on `caplifive_r30r31_1bfff7776` (2026-09-12)

Control first, `--tail --arena` last. **Control PASSED** — `k800 retval=4, cycles=4521, instret=1089`
— so the boot carries a verdict. Driver rc=0, all four arms ran, board restored.

| arm | | image (sha256, 16) | board cycles | board instret |
|---|---|---|---:|---:|
| 1 | control `k800` | — | 4,521 | 1,089 |
| 2 | domain, `main --size 1 --verify` | **`2f4e6b73b85b569e`** = cell ④ | **2,639,069,185** | — |
| 3 | native baseline, same workload | **`f4cf7caed144d952`** = cell ① | **2,176,757,779** | 578,533,909 |
| 4 | `--tail --arena 1419584 --tables 1750285` | `2f4e6b73b85b569e` | — | — |

*(Host `b576fd27f4efe6c3` on every arm. The hashes were added 2026-09-12 after an audit found this
table cited its arms by LABEL only — the exact breach of the cite-by-hash rule that R-29 exists to
prevent, and here it was load-bearing: without them the record could not distinguish "the bridge ran
and failed its band" from "this was never the bridge".)*

> **⚠ RETRACTED 2026-09-12: "THE BRIDGE PAIR HOLDS" — THIS WAS NOT THE BRIDGE ARM.** The agreed
> protocol was §7k's images unchanged, one post-flash boot, ratio against 1.220 within the 0.171 pp
> cross-boot band. **sw59 ran different images on both arms** — `2f4e6b73b85b569e` /
> `f4cf7caed144d952` here against sw56's `49994ed31852` / `072595ff0866` — so 1.2124 against 1.220
> is not a bridge measurement at all, and the 0.76 pp gap (4.5× the band) is a build difference
> rather than a band failure. The headline asserted a re-tie the arm could not deliver, while the
> body correctly caveated the build change: the caveat was right and the headline overrode it.
> (Found by the bench lane's audit; the hashes that settle it are in the table above.)

**What sw59 actually shows.** Ratio **1.2124** on a *different domain build* (this one carries the
lookaside fix), across a bitstream change — a term neither precision regime was ever measured over.
That is within a percent of the old build's relationship on the old bitstream, which is **a good
sign and not a re-tie**: it says the capability/native relationship did not move materially, and it
does not license carrying §7f–§7k forward. CPI is 3.81 on the domain arm and 3.76 on the baseline,
both inside the 1.13–6.44 band, so both arms did the work.

**THE BRIDGE IS STILL OWED, and it is the cheapest arm on the list:** §7k's own images unchanged —
`speedtest1_seven.dom` (`49994ed31852`) against `speedtest1_baseline` (`072595ff0866`) — one boot,
ratio against 1.220 in the 0.171 pp band, both absolutes recorded. Note the baseline currently
staged in the overlay is `24cb59fa7dbfb8fb`, the lookaside build, **not** §7k's.

**One discrepancy, recorded rather than smoothed — and RESOLVED 2026-09-12:** the baseline's board
instret is 578,533,909 where this session's QEMU `-icount` gave 545,623,496 for the *same binary*,
6.0 % apart on a quantity that should be deterministic. **It is the §7k tick asymmetry and nothing
else.** §7i derives that the board baseline's instret carries the timer tick and so lowers every
ratio by ~6 %, predicting a ticked count **6.06 %** higher for `main`; sw59 reads
578,533,909 / 545,623,496 = **6.03 %** higher. They agree to 0.02 pp. Cross-referenced here so the
next reader does not reopen it. It does not touch the ratio above, which is cycles/cycles.

#### THE R-30/R-31 ARM DID NOT TEST R-30/R-31, AND THE REASON IS STRUCTURAL

Arm 4 ran clean to `SQ: H/return`, then:

    SQ: released tables rc=0
    SQ: released pool  rc=1
    RCLM:00000000        (on all four shares, unchanged)

**`rc=1` IS NOT A FAILURE.** `libcapstone.c:577` — `/* 1: revoked, the slot kept */`. The pool *was*
revoked; only the region slot was not popped. This lane first read it as a regression against the
pre-flash `rc=0`, which was wrong, and is corrected here rather than left standing.

**`RCLM = 0` IS NOT THE MASKING SIGNATURE EITHER — the pre-registered reading was wrong about this
arm.** The reclaim is guarded at `sbi_capstone.c:1309`, `if (cap_type(r) == 3 /* UNINIT */)`, and it
sits on the **SHARE** path: it fires when a share finds a handle that a *previous* revoke left
UNINIT. Arm 4's structure is create → share → enter → return → **revoke at teardown**, and nothing
shares afterwards. So the reclaim was **unreachable by construction**, and `RCLM = 0` is the expected
reading for this arm rather than evidence about the silicon.

**What this costs and what it buys.** It costs the boot's headline: R-30/R-31 remain unverified on
silicon. It buys the design of the arm that *would* verify them, which the "revoked, the slot kept"
return makes possible: **revoke a REV_BORROWED region, then SHARE IT AGAIN in the same run.** The
second share is what reaches `:1309` with an UNINIT handle. Any arm whose only revoke is at teardown
cannot test this, which retires the `--tail --arena` invocation as the R-30/R-31 instrument.

**The positive control did fire, and it is the reason this is diagnosable at all.** `RCLM` is emitted
on every share, so the four `RCLM:00000000` lines prove the reporting path is live and readable —
a zero here is a real zero, not silence. Without that the same output would have been indistinguishable
from a counter that cannot be read.

### §4g.3 — THE R-30/R-31 FIX IS VERIFIED IN THE RTL THAT IS ON THE BOARD (2026-09-12, simulation)

Run at the **flashed revision** `1bfff7776` in a detached worktree, and against `66c4e7517` — the
revision that was resident until this session — as a matched negative control. The two test binaries
are byte-identical across the pair (`sha` checked, `ebac051fd47d3eb4` / `65f35ea4359e2c48`); the only
difference is the RTL, and between those revisions `core/` differs in exactly two files,
`capstone_dyn_unit.anvil` (+27) and `capstone_flu_unit.anvil` (+39).

| test | `66c4e7517` (pre-fix) | `1bfff7776` (**flashed**) |
|---|---|---|
| `r30-fill-init` | **FAILED**, tohost=11, 506 cyc, 1 `Exception:` | **SUCCESS**, 506 cyc |
| `r31-revoke-cursor` | **FAILED**, tohost=11, 501 cyc | **SUCCESS**, 490 cyc |

**The gate discriminates, which is what makes the PASS mean anything.** A clean result is not
evidence until the check is known to fire, and here it fires on exactly the RTL that lacks the fix.
Every cycle count is ~500 against a `+time_out=2000000` that reports ~2,000,013 on a hang, so none of
these is a timeout masquerading as a pass.

**NECESSARY, NOT SUFFICIENT, and the limit is specific.** `r30-fill-init.S` fabricates its UNINIT
capability with the Custom3 debug ops — R-30's own registry entry calls that "a test working around
the defect rather than reporting it" — and neither test runs through the monitor's real share/revoke
path or inside a capability domain. So this establishes that **the fix is present and works in the
RTL now flashed**, and does not yet establish that the monitor's reclaim fires on silicon. The board
probe in §4g.4 is what closes that.

### §4g.4 — BOOT sw60: **R-31 IS FIXED ON SILICON. R-30 IS NOT.** (2026-09-12)

The first arm ever to reach the monitor's reclaim on hardware. Control passed
(`k800 retval=4, cycles=4517`), so the boot carries a verdict.

**Read the LAST block of the capture, not the first.** The console replays ~548 KB of prior boots on
connect, and sw59 was also a four-arm boot with the same arm labels, so `### TEST 1/4 START` occurs
four times in this log. Scoping to the first occurrence yields sw59's numbers exactly — 2,639,069,185
and 2,176,757,779 — which look entirely plausible as sw60's. They are not.

#### The probe arm, verbatim

    SQ: released pool rc=1        <- precondition: revoked, slot kept (structural, pool released first)
    SQ: RR/share-A
    RGID:00000014  AREV:00000001  <- region 20, REV_BORROWED
    SHA2:00000003                 <- cap_type(r) = 3 = UNINIT
    BASE:AC100000  ALEN:0015A940  <- the 1,419,584-byte arena
    RCLM:00000000
    RCSH:000006C0                 <- fill shortfall, 1,728 bytes
    BASE:AC100000                 <- then the designed while(1) halt

**R-31 IS FIXED, and this is the direct evidence.** `SHA2` is `cap_type(r)`, emitted at
`sbi_capstone.c:1276` *before* the reclaim guard. It reads **3 = UNINIT**. On the previous bitstream
REVOKE returned LINEAR (0) — that is R-31 — and the whole reclaim was skipped. **`RCPR` did not
fire**, so `cap_cursor == cap_base` as well: revoke returns an UNINIT capability with its cursor at
base, exactly as the spec requires. Both halves of R-31's contract now hold on hardware.

**R-30 IS NOT FIXED, and the shortfall is not the documented one.** The fill ran and stopped
**1,728 bytes** short of `end` — `0x6C0`, which is 108 granules of 16 bytes — out of an arena of
1,419,584. *The unit is read off the macro, not off the tag's name,* because the two ends disagree:
`C_RECLAIM_FILL` (`sbi_capstone.c:259`) sets `n = (end - base) >> 4`, a GRANULE count, and
`C_RECLAIM` then reuses that same register for its result — `lcc` field 2 (cursor), `lcc` field 4
(end), `sub` — so the value that reaches `RCSH` is `end - cursor` in BYTES. In granules 1,728 would
read as 27,648 bytes and every ratio below would be wrong by 16×. R-30's registry entry describes a **one-byte** shortfall: filling an UNINIT region leaves
the cursor AT `end` where INIT requires PAST it. 1,728 bytes is a different quantity and is **not
explained here**. Stated as a measurement, not a diagnosis.

**What this does and does not close.** It closes the question the flash was for on the R-31 side, on
silicon, through the monitor's real share/revoke path rather than a fabricated capability. It leaves
R-30 open and re-characterised: the defect survives the fix, at a scale ~1,728× the documented one.
The RTL simulation in §4g.3 passed `r30-fill-init` at this same revision — and that test fabricates
its UNINIT with Custom3 debug ops on a small buffer, which is precisely the kind of gap between a
directed test and the real path that this arm exists to expose.

#### The lookaside pair, banked on silicon

| | image | board cycles | board instret |
|---|---|---:|---:|
| ⑤ domain, lookaside | `ccb73bc08db39990` | 2,551,506,640 | — |
| ② native, lookaside | `24cb59fa7dbfb8fb` | 2,107,533,496 | 567,065,689 |

**⑤/② = 1.2107**, against **④/① = 1.2124** from sw59. The capability-ABI cost on silicon is
**~1.21, and the two allocators are INDISTINGUISHABLE AT THIS PRECISION** — which is a weaker and
more defensible claim than the one first written here.

> **⚠ CORRECTED 2026-09-12: this said "does not depend on the allocator".** The separation is
> **0.17 pp against a 0.171 pp cross-boot band — 0.99× the band**, so these two silicon numbers
> cannot resolve a difference at all, in either direction. "Indistinguishable at this precision" is
> what they support; "independent" is a claim about the world that they do not. (Bench lane's audit.)
>
> **And the stronger evidence points the other way, slightly.** The QEMU pair — 1.2701 vs 1.2676,
> 0.25 pp, deterministic to 1.3e-7 — *is* resolvable, and it shows a small but real dependence, with
> lookaside costing marginally less. So across both platforms the supportable summary is
> **"barely depends"**, not "does not depend". The silicon pair is consistent with that and simply
> too coarse to see it.

### §4g.5 — BOOT sw61: the Sublet cell on silicon, and INIT is NOT unreachable (2026-09-12)

Control passed (`k800 retval=4`). Cell ⑥, image `ceeded2533a74bce`:

    SPEEDTEST1-CYCLES 2797516229  HEAP 910008  RC 0
    sublet: split=5508 mrev=37899 delin=32565 revoke=37899 init=5334

**`init = 5334`, NON-ZERO ON SILICON — this lane predicted 0 and was wrong.** After sw60 showed the
monitor's reclaim failing with `RCSH` (fill short of `end`), the expectation written down was that
R-30 would block Sublet's `init` too and the counter would read 0, the masking signature. It does
not. Every counter is **bit-identical to the QEMU run** — `5508 / 37899 / 32565 / 37899 / 5334`,
every field — so the Sublet port performs 5,334 successful INITs on this silicon and the discipline
is fully exercised.

**THIS RE-OPENS R-30'S CHARACTERISATION.** The registry entry says INIT is *unreachable* — filling an
UNINIT region leaves the cursor AT `end` where INIT requires PAST it. On the same bitstream, in
adjacent boots: the monitor's reclaim of a 1,419,584-byte region falls 1,728 bytes short (sw60,
`RCSH:000006C0`), while the domain's own 5,334 INITs succeed. **INIT is plainly reachable.** Whatever
sw60's shortfall is, it is not "INIT can never be satisfied", and the two readings have to be
reconciled before R-30 is described either way. Stated as the conflict it is, not resolved here.

**What that counter cannot say.** `init` increments when the domain's INIT returns without faulting,
so 5,334 is evidence about REACHABILITY and nothing else — it does not attest to the cursor or the
bounds INIT produced. A defect of the shape "INIT succeeds but yields wrong bounds" would print
exactly this number, and bit-identity with QEMU does not separate them either: both sides count the
same non-faulting returns. So **INIT is reachable** is the claim, and it is the only one the
instrument carries; *INIT is correct* is not measured here and must not be written anywhere from
this row.

#### The Sublet CONFIGURATION costs 9.6 % on silicon against 1.8 % on QEMU — and that gap is the point

> **⚠ THIS HEADING SAID "the discipline" until 2026-09-12, and that was the already-retracted
> claim reappearing in the summary.** The QEMU 1.8 % was retracted as a *discipline* cost in
> `ea64117a18f7` because the arms differ in heap geometry (HEAP 910,008 against 2,097,152). **The
> silicon pair sw61/sw60 carries the identical mismatch**, and the body below has always said so —
> but the heading, and both state-doc rows, asserted the retracted form. The body was right and the
> summary overrode it, which is the same failure shape as the bridge headline above. **The 5.5×
> figure inherits the caveat:** it is a ratio of two comparisons each of which carries a geometry
> term, so it is suggestive of the O(bytes) reclaim rather than a measurement of it.

| | domain cycles | vs ⑤ |
|---|---:|---:|
| ⑤ lookaside (`ccb73bc08db39990`) | 2,551,506,640 | — |
| ⑥ Sublet (`ceeded2533a74bce`) | 2,797,516,229 | **1.0964** |

QEMU put the same pair at 1.0176. The silicon figure is **5.5× larger**, which is what the reclaim
being O(bytes) predicts: one store per 16 bytes is memory-bound work that `-icount` counts as one
instruction each and silicon pays cache and memory latency for. It is the clearest case in this
corpus of an instruction count understating a cost, and it is why §7 is silicon-only.

**The geometry caveat carries over unchanged and is not a footnote.** ⑥ runs `HEAP 910,008` against
⑤'s `2,097,152`, so 1.0964 is the cost of the Sublet *configuration* against the lookaside
configuration, each at its own working geometry — not the discipline in isolation. ⑤ cannot be
rebuilt at ⑥'s heap (it faults; image `7cc434e807570136`).

### §4g.6 — BOOT sw62: the 1,728 bytes are BOUNDS RE-ENCODING, not a failed fill (2026-09-12)

On `caplifive_r30r31_1bfff7776`, monitor `d1bd7e4`, firmware `5c1d8fc7e40a`. Control `k800
retval=4`. Four arms, one image (`ccb73bc08db39990`, the same cell5 image sw60's probe used), three
arenas differing only in size — so arena size is the only variable against sw60.

**The predictions were written into the driver header and into `ISSUES.md` BEFORE the boot**, because
the two accounts on the table differed numerically and the result had to be unable to fit either
after the fact. Bounds compression predicts `round_up(N, 2^(E+3)) − N`; a proportional store-failure
rate predicts `1,728 × N/1,419,584`.

| arm | arena | granule | compression predicted | store-failure predicted | **measured** |
|---|---:|---:|---:|---:|---|
| 2 | 1,419,264 | 2,048 | 0 — no halt | ~1,728 — halt | **clean, no halt** |
| 3 | 709,632 | 1,024 | 0 — no halt | ~864 — halt | **clean, no halt** |
| 4 | 354,880 | 512 | **448** | 432 | **`RCSH:000001C0` = 448** |

Both granule-aligned arenas reclaimed cleanly and the monitor's reclaim counter advanced 0 → 1 → 2,
so the reclaim genuinely ran and completed on each rather than being skipped.

**Arm 4 is the finding in two numbers.** `RCCU:00056A40` = 354,880: the cursor reached the TRUE end,
so all 22,180 stores advanced and **none failed**. `RCEN:00056C00` = 355,328 =
`round_up(354,880, 512)`. Their difference is 448, equal to `RCSH`, so the instrument's self-check
holds and the shortfall is the rounding and nothing else.

**One capability reported two different `end` values inside one arm.** `ALEN` is traced on the share
path before the fill, cursor still at base: **354,880**, the exact requested size. `RCEN` read the
same region after the first store moved the cursor: **355,328**.

Mechanism, exposure and the firmware mitigation are in **ISSUES R-33**. In one line: `compress_bounds`
(`ariane_pkg.sv:787`) uses an exact form only while the cursor sits at the low bound, and otherwise
rounds the top up to a `2^(E+3)` granule (`:827-828`); `STC` is a DYN op (`decoder.sv:1309`) whose
`rs1` is re-compressed on writeback (`ex_stage.sv:1188`).

**Consequences for numbers already in this document.** §4g.4's 1,728 is
`round_up(1,419,584, 2048) − 1,419,584` exactly, and is not evidence of any failed store. §4g.5's
5,334 successful INITs are consistent rather than anomalous: the `E == 0 && len[12] == 0` sub-case
(`ariane_pkg.sv:818-821`) is exact, so small regions never round. **No performance figure in this
document is affected** — every cycle count here comes from arms that completed, and this defect
either halts the monitor or is absent.


## §7 — Timing closure across every routed build (2026-08-27)

**No bitstream this project has ever produced has closed timing.** Seven distinct commits, **eleven
routed builds**, every one negative; range **−10.629 to −16.400 ns**, best **−10.629 ns** against a
**40.000 ns** period (25 MHz,
confirmed from the report's own clock definition and from the MMCM's
`CLKOUT1_REQUESTED_OUT_FREQ` of 25).

Every figure read from that build's own post-route report,
`work-fpga/ariane_xilinx_timing_summary_routed.rpt` inside its archived tarball, **Intra Clock
Table row `clk_out1_xlnx_clk_gen`**.

| build | WNS (ns) | failing / total endpoints | tarball bytes |
|---|---:|---:|---:|
| `39b21639d` | −10.629 | 96,727 / 174,481 | 407,871,086 |
| `76b7f2afc` | −12.084 | 93,200 / 174,275 | 405,677,186 |
| `84ed6eafb` | −13.516 | 103,197 / 175,200 | 407,837,655 |
| `52fa06b9d` | −14.125 | 104,238 / 174,461 | 392,443,910 *(arm A, retiming OFF)* |
| `52fa06b9d` | −14.832 | 104,457 / 174,785 | 407,010,879 *(arm B, retiming ON)* |
| `80843404c` | −16.400 | 102,769 / 174,275 | 405,480,965 |
| `6f8345fdb` | −13.491 | 99,879 / 173,789 | ~396 MB *(S-12 fix, debug tree TIED OFF)* |
| `5097eb166` | −15.311 | 101,782 / 174,895 | ~400 MB *(S-12 fix, instrumented)* |
| `947327f6d` | −11.717 | 97,438 / 174,756 | 403,665,530 *(rebuilt `fpga-testing-dev-clean`: same fixes, instrument NEVER ADDED; 2026-09-07)* |
| `ef5a8eaf2` | −12.733 | 101,143 / 174,188 | 404,402,489 *(`947327f6d` + the registered switch-in-progress flag; 2026-09-07)* |
| `66c4e7517` | −12.425 | 102,508 / 174,960 | 399,051,406 *(`ef5a8eaf2` + the R-25, R-26 and R-27 RTL fixes; 2026-09-09)* |


### The R-25/R-26/R-27 build, `66c4e7517` (2026-09-09)

Three RTL fixes over `ef5a8eaf2`: the R-26 pipeline flush after a committed capability CSR write
(`csr_regfile.sv`), the R-25 `INIT` guard that nulls `rs1` when `rs1 != rd`
(`capstone_flu_unit.anvil`), and the R-27 drain that retires a revocation-node response whose
requester was flushed (`ex_stage.sv`). Synthesised at 40 ns with no flow edit; guard exit 0 in
1 h 19 m, synthesis peak 25.90 GB against a 100 GB ceiling. Bitstream 11,443,722 bytes, sha256
`b03bd9673b9a685c31dff541fce1e7ba07b7ce9901e51051a19ac31e21652da3`; the artifact is retained on the
synth machine under the synth machine account's scratch directory.

**Provenance of that hash, stated exactly.** It is the synthesis lane's computed value, checked by them
against both copies on that machine — the in-tree `work-fpga/ariane_xilinx.bit` and the same member inside
the run tarball — and confirmed identical, with no third copy under `ariane.runs/impl_1` (the flow's own
Makefile has already moved it). **Transferred and independently confirmed 2026-09-09**, on the
project lead's authorisation: the board lane streamed the tarball member to the working machine as
`~/capstone-artifacts/bitstreams/caplifive_r25r26r27_66c4e7517.bit` with a `.sha256` sidecar, and the value
now has three independent computations in agreement — the synthesis lane's on its own machine, the board
lane's on arrival, and a third by the RTL lane against the landed file, all `b03bd967…52da3` at 11,443,722
bytes. The transfer had to originate from the working machine: the synth machine has no route outward, no
name resolution and no outbound key. **Nothing has been uploaded to the board console and nothing flashed**
— the flash gate is unset and the decision is the project lead's.

The earlier version of this paragraph said the hash was unverified by transfer, which was true when
written; it is superseded rather than deleted because the sequence is the point. Read a mismatch against
this value as a transfer problem only after re-checking the source, since the first quote of it came from
the in-tree copy while being described as the tarball member's. The file carries its commit in its name and
its hash in a sidecar, which is the practice worth keeping: a bitstream named for a property rather than a
commit has twice on this project travelled further than the artifact that carried it.

**The prediction was written before the run and both halves held:** WNS in [−15.3, −11.7] read
−12.425, placed LUTs in [168.9 k, 170.5 k] read 169,207. The stated reasoning — one flush term, one
null write and about twelve flops of drain logic cannot move these measurably — is borne out.

| quantity | `66c4e7517` | `ef5a8eaf2` | delta |
|---|---:|---:|---:|
| WNS, `clk_out1_xlnx_clk_gen` (ns) | −12.425 | −12.733 | +0.308 |
| failing endpoints | 102,508 / 174,960 | 101,143 / 174,188 | +1,365 |
| Slice LUTs (placed) | 169,207 (83.03 %) | — | — |
| LUT as logic | 167,353 (82.12 %) | — | — |
| Slice registers | 93,145 (22.85 %) | 92,817 | +328 |

The register delta is the direction drain flops should push, and the opposite of the unexplained
−284 on the `ef5a8eaf2` build.

**This row does not license a flash, and must not be read as doing so.** It fails timing at 40 ns
like every build in the table; it is second-best of the family behind `947327f6d`'s −11.717 and
better than the flashed `5097eb166`'s −15.311 by 2.886 ns, but "better-timed than the one already on
the board" is not a licence — the shift rule puts closure for this design at roughly 53–55 ns.
Neither does the launch census: its worst launch is `dom_switcher/cur_idx_q_reg[0]`, which is inert,
but that is the same shape `5097eb166` showed before a second-launch query found a live cone behind
it on 99.8 % of its endpoints, and that query has NOT been run on this checkpoint. See the clean-tip
verdict and its 2026-09-08 retraction before citing the census for anything. A flash remains an
empirical risk decision and the project lead's.

Other gates on this build, for the record: `write_bitstream completed successfully` once against a
negative control of 0 and a positive control of 6; zero `DRC LUTLP-1` against 44 DRC mentions in the
same log; 100 `found timing loop` lines, identical to `ef5a8eaf2` and the whole lineage; routed
legally with zero illegal or unroutable nets.

**Read the right row.** `eth_rxck` is the *first* "Failing Endpoints" line in that report and it
reads healthy while the CPU clock fails. That trap has caught this project before.

**Deliberately absent, not counted as zero:** `1cb22e30a`, `c2211c9a8`, `eaa4e7984`, and the
killed retiming-ON attempt produced **no routed report** — they never routed, so they are outside
the claim rather than scored in it.

Provenance: read from the archived artifacts by the synthesis lane, 2026-08-27; artifacts
retained on that machine. Any figure can be re-verified against its source.

**Related correction, same date.** "Retiming-ON does not complete with this RTL" is **refuted**:
the run that appeared to die was killed by a memory ceiling that had counted a *second concurrent
run's* collector against it. Rerun with correct process scoping it peaked at **21.15 GB**,
completed the full flow, and did synthesis **41 min faster** than retiming-OFF (213 vs 254). The
flow deviation was never necessary: it bought nothing, cost 41 minutes a build, and was adopted
on the strength of a comment that disagreed with working code. On timing the two arms are a
**trade, not a dominance** — OFF routes marginally better (−14.125 vs −14.832, 104,238 vs 104,457
failing), ON synthesises 41 min faster, and 0.7 ns against ~174,000 endpoints is no meaningful
difference. This strengthens CLAUDE.md's "do not change the synthesis flow"; nothing there needs
changing.

> **CORRECTED 2026-09-04 — retained as the record of what was fixed.** The paragraph above
> originally read "it produced the worse-timed build", which contradicted this document's own
> table; the table is the sourced side and the text has been fixed. Both arms are `52fa06b9d`,
> read from their own
> post-route reports: retiming **OFF** is WNS **−14.125** with **104,238** failing endpoints;
> retiming **ON** is **−14.832** with **104,457**. Less-negative WNS is better — this document
> says so itself two paragraphs up ("best −10.629 ns") — so **OFF is the better-timed build on
> both metrics, not the worse one.**
>
> What the measurements actually support is a **trade, not a dominance**: retiming-ON synthesises
> **41 minutes faster** and retiming-OFF routes **marginally better-timed**. The differences in
> slack (0.7 ns) and endpoint count (219 of ~174,000) are small enough that the honest reading is
> "no meaningful timing difference, and ON is faster".
>
> **The conclusion survives; its stated cause does not.** "Do not change the synthesis flow" is
> still right, but not because turning retiming off produces worse timing — it does not. It is
> right because the deviation bought nothing, cost 41 minutes a build, and was adopted on the
> strength of a comment that disagreed with working code. Anyone re-deriving the rule from the
> "worse-timed" claim will find the numbers contradict them and may discard the rule with it,
> which is the specific harm this correction exists to prevent.

## Rate ladder for SQLite on silicon — started 2026-08-27, current compiler

**Why this exists.** The standing claim is "SQLite passes its correctness workload on silicon,
3/3". Two things make that insufficient. The rate was never established — three reps only — and
the extended workload **contains a two-table join**
(`sqlite_capstone_domain.c:1439`, `SELECT COUNT(*) FROM nums JOIN link ON nums.label = link.label`),
which is the construct S-12 triggers on at a measured **54% per draw**. If that rate applied here,
3/3 clean has probability ≈ 0.10. Either the 3/3 was luck, or the join SHAPE matters
(`JOIN ... ON` over an indexed column vs `qj2`'s cartesian `FROM t1, t2`).

**And the 3/3 was measured on the OLD compiler.** The `lcc`→`mv` change rewrites ~192 sites in the
`-O0` image, so nothing currently validates SQLite-on-silicon for the shipping toolchain.

### Boot 1 — resident `caplifive_s07clear_84ed6eafb.bit`, no reflash

Four DISTINCT draws (`CAPSTONE_TEXT_PAD` 0/32/64/96, sha256 verified 4-of-4 unique), extended
workload, no `--slt`.

| draw | outcome |
|---|---|
| `sqr0` | **returned** — `EXTENDED_PASSED`, `MEMORY_PASSED`, rc=0 |
| `sqr32` | **returned** — `EXTENDED_PASSED`, `MEMORY_PASSED`, rc=0 |
| `sqr64` | **INFRASTRUCTURE WEDGE**, monitor tag `SPLB:0000E010` — NO VERDICT |
| `sqr96` | never ran — collateral |

**`SPLB` is a MONITOR spin tag, not a domain result:** `split_out_cap`'s unimplemented exact-fit
case, an M-mode `while(1)`, which the monitor's own comment records as wedging runs 5-7 in 4 of 4
boots and as the source of a large share of this campaign's random wedges. Conflating it with a
domain wedge produced a confident false localization on 2026-08-06; the driver now separates them.

**Two clean draws on the current compiler.** That is the first board evidence that today's
toolchain changes did not break SQLite on silicon — nothing else covered it.

**Practical yield is ~2 big domains per boot**, because `split_out_cap` spins on the third. So
n ≈ 30 needs on the order of 15 boots, not the 8 a 4-slot budget would suggest. Worth knowing
before committing to the ladder.

### Boots 2-7 — completed 2026-08-27

Twelve further draws, every one a DISTINCT image (`CAPSTONE_TEXT_PAD` 32…416, sha256 checked
2-of-2 unique per boot before staging), extended workload, resident bitstream, no reflash.

**RESULT: 14 clean draws, 0 domain wedges.** Every boot: `EXTENDED_PASSED`, `MEMORY_PASSED`,
`rc=0`. Verified per boot with zero `SPLB`, zero infrastructure classifications and zero wedges,
so none of the fourteen is a mis-attributed monitor spin.

| if the extended workload's join behaved like `qj2` (54% wedge/draw) | probability |
|---|---|
| 4 clean | 4.5e-2 |
| 8 clean | 2.0e-3 |
| **14 clean** | **1.9e-5** |

**So it does not.** The extended workload's `JOIN ... ON nums.label = link.label` and `qj2`'s
cartesian `FROM t1, t2` are both two-level where-loops and they behave completely differently on
silicon. **The variable is not "two levels" — it is something that differs between these two join
forms.**

**What NOT to conclude, because it was already killed once.** The obvious guess is that SQLite
builds an automatic index for the equijoin, turning a repeated inner SCAN into a SEARCH. That
theory is on file and was refuted: `02eda1190ca4` found `p11_smalljoin` doing
`SCAN t1` + `SEARCH y USING AUTOMATIC COVERING INDEX`, but `4534e1d0f302` then killed it —
`q_two` has no WHERE clause, so the planner builds no automatic index and no bloom filter, **and it
wedges regardless**. Do not re-derive it.

**The rule that survives from that trail is the one to apply here:** *on a query engine, same shape
of SQL is not same execution plan, and the plan must be READ rather than inferred from the text*.
Neither plan has been read. That is the next step, and it is board-free — `EXPLAIN QUERY PLAN` on
both forms under the QEMU reference model.

### What this settles for the paper

* **SQLite's correctness workload runs reliably on silicon on the CURRENT toolchain: 14/14.**
  This also revalidates the 2026-08-27 compiler changes (128-bit store merging, `lcc`→`mv`,
  GEP speculation), which nothing else covered — the previous 3/3 was measured on the old compiler.
* **S-12 does not block it.** S-12 is specific to a query shape the workload does not use.
* Still **correctness, not performance**: no admissible timing number comes from these runs.

**Planning fact, measured:** only TWO large SQLite domains per boot carry a verdict. At slot 3 the
monitor's `split_out_cap` spins (`SPLB`) — the same image that returned at slot 1 was created
(`SQ: A/dom-ok`) and never entered (`SQ: G/enter` = 0) at slot 3. That is infrastructure, not a
domain result, and conflating the two produced a false localization on 2026-08-06.

## SLT RUNS FULLY ON SILICON — and the S-12 trigger is narrowed to an unindexed nested SCAN

**The plans were READ, not inferred** — the rule this project learned the hard way, since
`sqlite3WhereCodeOneLoopStart` is the where-loop CODE GENERATOR and the wedge is at PREPARE time.
`EXPLAIN QUERY PLAN` is compiled out of the domain (`SQLITE_OMIT_EXPLAIN=1`), so this was read from
a native build with the domain's planner-relevant defines:

| query | plan | silicon |
|---|---|---|
| extended workload `JOIN … ON` | `SCAN nums` + `SEARCH link USING AUTOMATIC COVERING INDEX` | **14/14 clean** |
| **`qj4`** (new, indexed) | `SCAN t1` + `SEARCH t3 USING COVERING INDEX idx_t3a` | **RETURNS** |
| `qj2` cartesian | `SCAN t1` + **`SCAN t2`** | wedges |
| `q_two` self-join | `SCAN t1` + **`SCAN y`** | wedges |
| `q_one` | `SCAN t1` | returns |

**"Two where-loop levels" is the wrong characterisation.** `qj4` and `qj2` are both two-level
joins, both on empty tables, run from the SAME domain image in back-to-back boots — the only
difference is whether the inner level is an indexed SEARCH or a repeated SCAN. One returns, the
other wedges.

**So the trigger is generating code for an UNINDEXED NESTED SCAN at level 2.** That is far narrower
than the working characterisation this investigation has used since the level-2 finding, and it is
consistent with everything on file: `4534e1d0f302` established the wedge is at PREPARE time, and
its refutation of the automatic-index theory said `q_two` gets no automatic index and wedges
anyway — which is exactly what the plan above shows.

### SLT on silicon: WORKS, fully

`qj4` on the board: `SLT-SUMMARY records=4 stmt_pass=3 stmt_fail=0 query_pass=1 query_fail=0
skip_big=0 oom=0 parse_err=0 completed=1`. Three statements and a **passing query**, including a
two-table join. This is the first SLT run on silicon to pass its query rather than merely complete.

**OPERATIONAL LIMIT, measured: exactly ONE SLT domain per boot.** Each SLT domain carves a 1 MiB
region (`SLT_REGION_SIZE`), and the SECOND `create_dom` fails — `SQ: A/dom-ok` absent, so the
domain is never created and NOTHING in it runs. This is not the `SPLB` monitor spin (`SPLB` = 0).

**A near-miss worth recording.** The first attempt ran `q_one`, `qj4`, `qj2` in one boot. `qj4` was
arm 2, did not return, and would have read as "the prediction is refuted" — but `A/dom-ok` was
absent, so its domain was never created and the arm carried NO verdict about the query. Re-run
alone in slot 1, `qj4` returned and passed. The driver's own comment names this exact trap: absence
of `A/dom-ok` means blaming that arm produces "a confident, entirely false localization", as it did
on 2026-08-06.

**Weight, stated honestly:** `qj4` is **N = 1**, and at the 54% per-draw rate a single return is
p = 0.46 by chance. The account does not rest on it alone — the extended workload is the same
indexed-inner shape at 14/14 — but `qj4` itself needs redraws before the pairing is quantitative.

### §7a — The price of on-chip observability, measured (2026-09-04)

`5097eb166` and `6f8345fdb` are the same S-12 fix from the same base (`80843404c`) differing
**only** by whether the debug tree is tied off. First clean single-variable measurement of
instrumentation cost on this design:

| | cost of the debug tree |
|---|---|
| placed LUTs | **+750** (0.37% of the 203,800-LUT device) |
| failing endpoints | **+1,903** |
| WNS | **−1.820 ns** |

**The timing cost is disproportionate to the area.** 0.37% of the device costs 1.82 ns out of an
already-failing 40 ns budget. Anyone proposing added on-chip observability on this design should
price it against this pair, not against LUT count.

Both routed legally: no DRC `LUTLP-1`, "found timing loop" = 100 on both, identical to the base.

**Qualified 2026-09-07 by a second build without the S-07 instrument.** `947327f6d` (the rebuilt
`fpga-testing-dev-clean`: the same fixes, the S-07 recorder/aperture layer never added at the RTL
level; the base's 12 debug-bank apertures and upstream's UART instruction tracer `core/tracer.sv`
remain, as on every build here) routed at **−11.717 ns**, **97,438** failing endpoints, **170,481**
placed LUTs (83.65%). That is *more* area than `6f8345fdb` (168,944, the WHOLE debug-LED tree tied
off) and than the fully instrumented `5097eb166` (169,694). The two removals are not the same
variable — one drops the S-07 layer, the other the entire tree — yet the build with more debug logic
left in came out 787 LUTs *larger* than the one with all of it. The run-to-run spread of this flow is
**unmeasured** — no commit has ever been built twice with identical settings here (the only repeat,
`52fa06b9d`, changed the retiming setting between its two runs) — so nobody can say whether 787 LUTs,
or the +750 above, is signal. **Do not cite either LUT figure as the instrument's area cost until a
same-settings replicate exists.** The timing direction
holds on both builds without the S-07 layer (−13.491 and −11.717 against −15.311); 947327f6d is the
best-timed fix-carrying build on record, bettered only by `39b21639d` (−10.629, a timing-experiment
branch). Same DRC/loop signature: no `LUTLP-1`, "found timing loop" = 100. The tracer itself is a
436-line trace buffer with a UART dump, synthesised unconditionally since it was added upstream; its
cost has never been measured (65,562 of this build's failing endpoints terminate inside it).
Launch census: 97,438 of 97,439 from `dom_switcher/req_en_q_reg[0]` (the busy level), 1 from the DDR
controller on `clk_pll_i` — a third distinct dom_switcher launch register across four builds. **Census verdict: NOT usable as a
board bitstream** — that register is the busy level that gates commit, and the trap-entry CSRs sit on
its failing cone (`bitstream-usability-is-the-census-not-the-slack.md`, 2026-09-07 entry).

**Qualified again 2026-09-08 by the fix build.** `ef5a8eaf2` (`947327f6d` plus one registered
switch-in-progress flag feeding `commit_stage`, `controller` and `frontend`; RTL otherwise identical)
routed at **−12.733 ns**, **101,143** failing endpoints, **170,410** placed LUTs (92,817 registers, 284 fewer
than the base for one added flop — unexplained, variance unmeasured). The three readings
pre-registered for it all hold — no failing path launched from the new flag, the flag's own input meets
timing, and `req_en_q` launches nothing that fails — so the busy-edge hazard is closed on this build.
Launch census: 101,143 of 101,143 from `issue_read_operands` (worst launch `lsu_valid_q`, the issue-to-LSU
valid, live on every memory instruction). **Census verdict: NOT usable as a board bitstream**, the shape
of `6f8345fdb`. Same endpoint population as `947327f6d` (tracer 65,562, identical count), different worst
launch: what the worst-launch census cannot see is whether an endpoint also fails from a second launch;
a per-checkpoint query on the three retained routed checkpoints is the instrument for that (census doc,
2026-09-07/08 entry). No bitstream from `fpga-testing-dev-clean` is usable; the resident `5097eb166`
stays the one in use. **Retracted the same night (census doc, RETRACTED 2026-09-08):** that query ran on
the resident's own routed checkpoint and found 101,604 of its 101,784 failing endpoints also failing from a
live register (the LSU bypass occupancy counter, −15.157). The census never licensed the resident either;
its board record does, and why the silicon works at all is unmeasured. All timing figures in this table
are unaffected; what is gone is the sentence that a failing build is fine because its launches are inert.

### §7b — SQLite logic tests on capability silicon, and what may NOT be claimed yet (2026-09-04)

**New, citable — and it is a LIVENESS result, not a correctness one.** The SQLite logic-test
corpus now executes in a capability domain on silicon: `s12stress` completes **120/120** as the
native x86 baseline does, and the corpus matches native **15/15** under QEMU. Resident bitstream
`caplifive_s12fix_5097eb166.bit`.

**⚠ "Matches native" means COMPLETED WITHOUT WEDGING, not COMPUTED THE RIGHT ANSWER.** The
queries return **no rows on both sides**, so the agreement is strong about liveness and nearly
vacuous about computed results. These files are wedge probes by construction and say so in their
own opening lines — `p8_trivial.test`: *"WEDGE PROBE, not a correctness test: expected values are
dummy, the signal is RETURNED vs WEDGED"*; `s12stress.test`: *"NOT a delta-debug rung — an
INSTRUMENT."* Every table is deliberately empty because S-12 fires at PREPARE time.

**Establishing SQLite correctness on capability silicon requires a corpus with populated tables
and real expected values. That has not been run.** Do not let this result stand in for it.

**Correction, 2026-09-05 (later the same day): it has now been run, once, and it passed.** Boot B8
(cycle-2 regression sweep, resident `caplifive_s12fix_5097eb166.bit`, control `k800 = 4` first) ran
`select1.test` from the stock SQLLogicTest corpus — 1031 records against **populated** tables with
**real** expected values — in the silicon-config SQLite domain (image `c01e6b89cad0f17a`, host
`a1895d35f768b5d0`) and read `records=1031 stmt_pass=31 stmt_fail=0 query_pass=1000 query_fail=0
completed=1`, identical to the native x86 baseline. That is the first SQLite **correctness** result
on capability silicon: 1000 queries with checked answers, zero divergences. It is one file of the
seven-file corpus that matches native under QEMU (10,807 records); the remaining six are being run
one boot each (see the campaign rows dated 2026-09-05 in `tests/board-results/` and the paragraph
below once they land). Until then the citable line is: *"SQLite 3.53.3 in a capability domain on
FPGA silicon executes SQLLogicTest `select1` (1031 records) with results identical to native."*

### §7c — The SQLLogicTest corpus on capability silicon (2026-09-05 → 2026-09-07)

Seven files, one boot each, control `k800 = 4` first in every boot, resident
`caplifive_s12fix_5097eb166.bit`, silicon-config SQLite (see the optimisation-level note below), each result read from the run's own
transcript segment and compared with the native x86 baseline produced by the same runner
> **Optimisation level, corrected 2026-09-10.** Earlier revisions of this section described the SQLite
> domain as "-O1". That is the level of the SUPPORT code only. The build chain:
> `build-slt-corpus-images.sh:35` invokes `run-sqlite-slt.sh` with no optimisation variable set and
> `run-sqlite-slt.sh` sets none either, so `build-sqlite-silicon.sh` takes its defaults —
> `OPT=${SQLITE_OPT_LEVEL:--O0}` at `:42` for the SQLite amalgamation and
> `SUPPORT_OPT=${SQLITE_SUPPORT_OPT_LEVEL:--O1}` at `:2724` for the support code. So the corpus images
> are **SQLite itself at -O0 with the support code at -O1**. Confirmed independently: a build with no
> optimisation variable set reproduces the corpus image hash exactly, which a different amalgamation
> level could not. The measurements are unaffected — only their description was wrong. The same
> correction was applied to the opt column of every `sqslt1m` row in `tests/board-results/2026-09-05.tsv`.

(`benchmarks/sqlite/slt/slt_runner.h`, `build-slt-native.sh`). Images: fresh main-checkout toolchain
(`libLLVMCapstoneCodeGen.so bfc039bf12e077f5`, clang embedding `fc4f826a16ca`), one image per
region/heap class, every image validated under QEMU on its own file before it was baked
(`tests/rtl-smoke/slt-corpus/build-slt-corpus-images.sh`). Rows: `tests/board-results/2026-09-05.tsv`.

| file | records | statements | queries | silicon vs native | boot |
|---|---|---|---|---|---|
| `negative-control.test` | 21 | 9 pass / **2 fail** | 6 pass / **4 fail**, 2 skipped, 1 parse error | identical — the comparator's positive control on silicon | sw23 |
| `evidence/slt_lang_aggfunc.test` | 80 | 12 / **1 fail** | 57 / **10 fail**, 1 skipped | identical, including the corpus's own artifacts | sw24 |
| `select1.test` | 1031 | 31 | 1000 | identical, 0 failures | B8 |
| `select2.test` | 1031 | 31 | 1000 | identical, 0 failures | sw27 |
| `select3.test` | 3351 | 31 | 3320 | identical, 0 failures (~5 min of execution) | sw28 |
| `select5.test` | 1436 | 704 | 732 | identical, 0 failures (2 MiB heap, 1 MiB stack) | sw26 |
| `select4.test` | 3857 | 1025 | 2617 + 215 not compared (184 for size, 31 empty results; see the correction under the first SLT table) | identical, 0 failures (4 MiB region, ~78 min of execution) | sw29 |

**What this establishes.** The two files with deliberate and known failures reproduce them exactly
on silicon (2 + 4 and 1 + 10), so a clean row is a clean row and not a comparator that cannot fire.
**All seven files — 10,807 records — are identical to native, zero divergences, on the current
bitstream and the current compiler.** The citable line: *"SQLite 3.53.3 in a capability domain on
FPGA silicon executes the SQLLogicTest `select1–5` files and the aggregate-function evidence file —
10,807 records, 8,746 queries with checked answers — with results identical to native x86, and
reproduces the negative control's deliberate failures exactly."* This supersedes §7b's "has not
been run": SQLite correctness on capability silicon now rests on the stock SQLLogicTest corpus, not
on wedge probes. Caveats, stated: one draw per file (the corpus is deterministic, but silicon has
known non-deterministic defects and a second pass would cost about an hour); the 9p share and the
console path produced VOID boots that were re-run rather than counted; and `select4` was the first
file whose region class (4 MiB) was carved on the board; it worked first time.


It is also **not** a performance result — no `mcycle`/`minstret` figures accompany it. So it
closes part of the **compatibility** axis, and neither the correctness nor the cost axis.

**⚠ Any SLT pass rate from before 2026-09-04 is VOID.** 12 of the 15 test files declared an
expected value for queries over **empty tables that return no rows**, so those expectations were
never evaluated: the files were built as wedge probes where "passes" meant *"did not wedge"*. The
corpus has been fixed and re-verified against the native baseline. **Re-derive any number that
rests on a pre-2026-09-04 SLT rate.**

**RETRACTED 2026-09-04, same day: my characterisation of this as an instrument "silently"
changing role was wrong.** Each file announces its role in its own opening lines (quoted above),
and the project lead pushed back on the same grounds. Nothing was silent and no new rule is
warranted. The actual defect was a *summary sentence* — "identical to the native x86 baseline",
which reads as correctness when the result is liveness. The lesson is about how a result is
described downstream, not about the corpus.

**⚠ S-12 must not be described as "fixed" in a paper yet.** `ref/ISSUES.md` now reads
**"ROOT-CAUSED, FIXED IN RTL, FLASHED — verification is CONSISTENT WITH FIXED, not proven"**. The
fix is real, synthesised and flashed, and the domain that trapped completes 4 draws of 4 — but the
pre-fix arm trapped 3 of 4, giving Fisher **p = 0.071**, and P(4 clean) against this project's own
~54% per-draw rate is **0.045**. The registry has already ruled 0.045 insufficient for a cure
claim elsewhere, so the internal-consistency argument, not merely the p-value, is what forbids it.
**Two more clean draws would give 0.0095.** Until then: "consistent with fixed".

**One prediction that failed, worth recording.** `5097eb166` **improved** timing over its base
`80843404c` — WNS **−16.400 → −15.311**, and **987 fewer** failing endpoints (102,769 → 101,782,
confirmed against §7's table) — despite adding a term to a stall condition, which everyone
expected to cost time. Whatever intuition predicted otherwise should not be trusted on this
design.

Provenance: board and RTL lanes, 2026-09-04.

### §7d — The CHERI-CVA6 bitstream RUNS on our Genesys2 (2026-09-09)

**First non-Capstone core executed on this board, and the first silicon evidence for the CHERI tag
path.** Build B of the zero-day-labs `cheri-cva6` fork (branch `genesys2-eval` `a9568ac2`; the synthesis comparison is in
`docs/plans/cheri-cva6-on-genesys2.md`, not yet in this file) was written
to the board's config memory **non-volatile**, and a bare-metal UART smoke test ran on it. Driven by the
board lane from `~/capstone-artifacts/cheri-cva6/board-package/`; records in
`~/capstone-artifacts/cheri-cva6/board-run-1/`. One session under the console lock, 14:48–14:54.

| step | reading |
|---|---|
| resident before / after | `caplifive_s12fix_5097eb166.bit` both times (restore verified) |
| write | `cheri_cva6_B_a9568ac2_25mhz.bit`, persistent, 90 s |
| bitstream live? | **yes** — post-flash UART is the fork's bootrom (`Hello World! / init SPI / status 0x25 ×2 / SPI initialized! / initializing SD...`), not Capstone's (`Hit any key to enter update mode`) |
| JTAG | `riscv.cpu tap/device found: 0x00000001`, irlen 5 — same as the Capstone SoC |
| load | 8,388 bytes to `0x80000000` in 0.08 s; `x/4i` shows the image's own first instructions |
| UART output | `T1 tag=1`, `T2 tag=1`, `T3 tag=0`, `T4 trapped=1 mcause=1c mtval=2a1`, `SMOKE PASS` — byte-identical to the Verilator transcript |
| DRAM mirror `x/7gx 0x80001000` | `1, c0de0002, 0, 1, 1c, 2a1, 80000150` — pass pattern; `trap_pc` is T4's `lc.cap` |

**What this establishes that simulation could not.** DDR3 calibration with this bitstream; **the tag
controller against real DDR** — a capability stored at `0x81000100` and reloaded keeps its tag, so the tag
table at `0xBFC00000` and the MIG address path work (this was the single largest unknown, since the shipped
fork constant overflowed DRAM and was fixed for these builds); an integer store clears the tag; the
capability exception path traps with cause `0x1c` and `mtval` naming the faulting register; the UART at
57600 from the 25 MHz core clock; JTAG and debug-module access to this SoC. The core ran at the 25 MHz the
bitstream was constrained for, i.e. the clock the synthesis comparison in
`docs/plans/cheri-cva6-on-genesys2.md` measured its +6.5 ns of slack at.

**What it does NOT establish.** Nothing about performance: no benchmark, no cycle counts, no `mcycle`
readings. Nothing purecap and nothing Linux-level — no CHERI Linux or CheriBSD port for this SoC is in the
tree, so any near-term comparison with Capstone stays bare-metal. Four CHERI operations were exercised, not
the ISA. The three RTL defects found in simulation (§ the plan doc) were not re-tested here.

**Method notes worth keeping.** The verdict is corroborated twice over: the console text and a DRAM block
the test wrote itself, at fixed addresses after `tohost`, with every UART poll bounded so a dead UART could
not have wedged the run. Before trusting any reading, the *live* bitstream was confirmed from the bootrom
banner: had the old bitstream still been live, the same image would have executed CHERI opcodes on the
Capstone core and produced illegal-instruction traps that read like a CHERI failure. The discriminator was
written down before the run, not after.

Provenance: cheri lane (package, test, analysis) and board lane (console), 2026-09-09. Plan and full log:
`docs/plans/cheri-cva6-on-genesys2.md`.

### §7e — What a capability-store fill costs on silicon, measured by a matched pair (boots sw52 + sw53, 2026-09-10)

> **CORRECTED 2026-09-10 by an adversarial audit, then EXTENDED the same evening by boot sw53.**
> The audit found four errors — the cache-line count (off by 4×), the direction of the cold-buffer
> caveat, impact arithmetic that counted the loop's instructions but not its cycles, and a claim that
> the monitor's loop is shorter than the rung's (it is the same length). sw53 then answered the two
> questions the audit could only mark OPEN, and gave the figure an error bar. **Read sw53's numbers
> as current: 24.1 cycles per store at n=3.** sw52's 23.6 came from a rung that has since changed
> (its retval control could not prove the pointer walk), so the two are not the same instrument.

**Why this number was needed.** The R-30/R-31 firmware half overwrites a revoked region before
reusing it. Whether that is affordable was the open question in the reclaim decision, and the answer
had to be given as a bracket because one quantity in it had never been measured: what 4 KiB of
capability stores costs on this silicon.

**Instrument.** Four ladder rungs sharing one header, each a four-instruction loop differing only in
its payload, all on the resident `caplifive_r25r26r27_66c4e7517.bit`:

| rung | loop body | oracle | sw52 | sw53 cycles | sw53 instret |
|---|---|---:|---:|---:|---:|
| `fillcost` | `stc zero,0(p)` · `cincoffsetimm p,p,16` · `addi k,k,1` · `bltu k,n,1b` | 1792 | 8,196 † | **8,639** (×3) | 1,175 |
| `fillnop` | `nop` · (same three) | 256 | 2,143 † | **2,466** (×3) | 1,163 |
| `fillwarm` | `fillcost`'s loop, run **twice** over the same buffer | 4096 | — | **16,133** | 2,233 |
| `fillsd` | `sd x0,0(p)` · (same three) — half the bytes, same 256 lines | 5888 | — | **8,383** | 1,179 |

† sw52 ran an earlier `fillcost`/`fillnop` whose oracles were 768/256; its absolute cycles are not
comparable with sw53's, only the derived per-store figure is. Control `k800` returned 4 in both
boots, and sw53 completed 9/9 arms with zero fault tags.

A normalised disassembly diff of the `fillcost` and `fillnop` `.dom` files shows **exactly one differing instruction** in the whole `.text` (`nop` ↔ `stc zero,0(a4)`); both
loops sit at image offset `0x36c`, so they occupy the same byte offset within a cache line and index
the same sets, and alignment cannot be the confound.

**The load-bearing evidence is the instruction census, not the return value.** Static count of
`fillcost_compute`: prologue 16, seed 1, three hoisted reloads 3, loop 4 × 256 = 1024, post-loop 6,
the `+512` path 6 (fillcost only), epilogue 6 — **1,062 / 1,056**. Measured instret 1,131 and 1,125
leave a **residual of 69 in both arms**, the harness bracket. That proves, independently of any
return value, that the four-instruction loop retired 1,024 instructions in each arm, that nothing
extra ran in either, and that the entire 6-instruction difference is the `+512` path. It matters
that this is the evidence: the *old* 19-instruction C loop also returned 768 under emulation, so the
retval has already failed once as a discriminator between the two implementations.

**Result — the marginal cost of the store, now with an error bar (boot sw53, 9/9 arms, `k800` = 4,
zero fault tags).**

| rung | oracle | draws | cycles | spread |
|---|---:|---:|---|---:|
| `fillcost` | 1792 | 3 | 8,649 / 8,632 / 8,637 → **8,639** | 0.20 % |
| `fillnop` | 256 | 3 | 2,472 / 2,466 / 2,459 → **2,466** | 0.53 % |

    8,639 - 2,466 = 6,173 cycles for 256 capability stores over 4 KiB
                  = 24.1 cycles per 16-byte capability store

The loop overhead is **cancelled, not assumed**: same iteration count, and both arms' instret differ
only by the branch bodies one takes and the other does not. sw52's single draw of the earlier rung
gave 23.6, so the two boots agree to 2 % on a quantity neither was tuned to reproduce. **The
within-boot spread is 0.2–0.5 %**, so the number is repeatable and the remaining uncertainty is in
what it means, not in the reading.

Each rung was also repeated at its own entry VA within the boot, and every repeat **returned** — so
R-3 (a domain reused at a repeated entry VA silently hanging) does not bite the ladder path. That is
worth recording separately from the measurement.

**The cache line here is 16 BYTES, so this is one line per store — 256 lines over 4 KiB, not 64.**
`CVA6ConfigDcacheLineWidth = 128` (`capstone_cv64a6_imafdc_sv39_config_pkg.sv:50` at `66c4e7517`)
is in **bits**, as `build_config_pkg.sv:25`'s `$clog2(DcacheLineWidth / 8)` shows. An earlier version
of this section said 64 lines and was wrong by 4×.

> **REPLICATED, boot sw54 (2026-09-10).** Every figure in this section was re-drawn on a second boot
> — on a **different firmware**, carrying the rebuilt CMA kernel module — and every arm returned its
> oracle with no fault tags. `fillcost` 8,626 (−0.15 %), `fillnop` 2,459 (−0.28 %), `fillwarm` 16,153
> (**+0.12 %**), `fillsd` 8,389 (**+0.07 %**). The derived numbers move in the third significant
> figure: per-store **24.09** against 24.12, warm pass 2 **87 %** of pass 1 against 87 %, plain `sd`
> **96.2 %** of `stc` against 96 %. The two conclusions below were each n=1 in sw53; they are n=2 now,
> and they replicate to a tenth of a percent.

**A WARM REGION IS NOT MATERIALLY CHEAPER — measured, and the cold-buffer caveat is withdrawn.**
The prediction was structural: `CVA6ConfigDcacheType = WT` (`:76`) and `wt_dcache_wbuffer.sv:43-44` —
a returning write ACK updates the cache only *if the word is present*, and "if the word is not
allocated to the cache, it is just evicted from the write buffer" — so a store to a resident line
still writes through and warm need not help. `fillwarm` runs the same loop **twice** over the same
buffer and read **16,133** cycles against `fillcost`'s 8,639. The second pass therefore costs
**7,494 cycles, at least 87 % of the first** (at least, because `fillcost`'s 8,639 includes prologue
and epilogue that `fillwarm` pays only once — the true first-pass figure is lower, so the ratio is
higher). An earlier version of this section called the cold buffer "closer to a ceiling than a
typical case"; on this cache that is worth at most 13 %, and the sentence is gone rather than
softened. It also means the ~8 % impact figure below applies to the monitor's real case, where the
region has just been in use.

**Cost to the reclaim — count the LOOP, not only the stores.** The monitor executes the whole loop,
so the marginal-store figure is the wrong numerator for an impact estimate. The monitor's own
`C_RECLAIM` body is `beq / stc / addi / j` — **four instructions, the same as this rung's**; an
earlier version of this section claimed it was one shorter, which is wrong. Subtracting fillcost's
~140 cycles of non-loop code, the fill itself is:

    ~8,540 cycles per 4 KiB reclaim   (of which 6,173 the stores, ~2,370 the loop the monitor also pays)
     1,024 instructions

Against **1 revoke per 28,829 instructions**, which is a **native x86, gcc -O2** measurement of
speedtest1 `main/size100` (`docs/history/22-07-2026_00-27-29_…-tier1-frequency-…md:26-27,43`) and
**not** a silicon measurement of the domain — the domain runs more instructions for the same work, so
every percentage below is **overstated** on that axis:

| baseline CPI | reclaim's share of cycles |
|---|---:|
| 3.17–3.81 — **speedtest1's measured range** (§7f) | **7.8 – 9.3 %** |
| 2.5 | 11.8 % |
| 1.5 | 19.7 % |
| 1.13 – 6.44 (the full on-silicon spread, §4) | 4.6 – 26.2 % |

So the figure to quote is **~8–9 % of cycles and +3.6 % of instructions at this workload's measured
CPI** — and the honest statement is that it is CPI-sensitive across the whole 3–25 % bracket the
decision was taken under, not that it "lands in the lower half" of it. The `fillwarm` result matters
here: because a warm region costs within 13 % of a cold one, this figure applies to the monitor's
real case and is not a cold-start artefact.

**Rate comparison, like for like.** `fillcost`'s **total** is 8,639 / 4,096 = **2.11 cycles per byte**,
against the separately measured **3.52** cycles/byte for a 1024-byte **copy** (line 122) — also a
total. The fill is cheaper than the copy, in the expected direction, since a copy loads and stores
where a fill only stores. (1.48 cycles/byte is the *marginal* rate and must not be compared against
that 3.52; the marginal rate at sw53's figures is 6,173 / 4,096 = 1.51.)

**The walk is now inside the control, and it was not on sw52.** `+512` keys on `fillcost_buf[0]` —
the *first* slot the loop touches, which reads back zero whether or not the pointer advanced — so
sw52's retval could not distinguish "walked 4 KiB" from "stored 256 times to one granule", and the
"4 KiB / 256 lines" framing rests on exactly that walk. Slot 255 is now seeded too and contributes
**+1024**, reachable only if the walk works. That is why `fillcost`'s oracle moved 768 → 1792 between
the boots: **a sw52 reading and a sw53 reading are different instruments**, and the oracle says so
rather than leaving it to a label.

**THE COST IS PER STORE AND IS ALMOST ENTIRELY NOT CAPABILITY-SPECIFIC — measured.** `fillsd` is the
identical loop with a plain 8-byte `sd` in place of the 16-byte `stc`: same 256 iterations, same
16-byte walk, so the same 256 lines are touched and **half the bytes are written**. It read **8,383**
cycles, a marginal **23.1 cycles per store** against `stc`'s 24.1 — **96 %**. So:

* the cost does **not** scale with bytes written (half the bytes, 96 % of the cost), it scales with
  **stores**, which is what a write-through drain does;
* the capability-specific part is about **1 cycle in 24**, ~4 %. The AXI adapter's shadow-tag
  transaction (`wt_axi_adapter.sv:108-123,153,413-442`) does not dominate, and it would not be
  expected to: `needs_tag` at `:153` fires for `DCACHE_LOAD_REQ` **and** `DCACHE_STORE_REQ`, so a
  plain store issues a tag transaction too — only with `tag_wr_value` 0 rather than 1.

So 24.1 cycles/store is **the write-through drain cost of a store on this bitstream**, and a capability
store costs a few percent more than a scalar one. Quoting it as a capability tax would be wrong.

**Also from this boot, and the reason the counter is in the firmware at all:** `RCLM:00000000`
appears on every share (9 of 9). Zero reclaims, as it must be where the guard cannot fire — and the
reporting path is now **proven readable on silicon**, which is the one property of it that could not
be tested after the flash.

### §7f — speedtest1 on capability silicon vs native, same boot, all three testsets (boot sw52, 2026-09-10)

**Pair ratios here carry three decimals; a comparison with another boot carries two — see the
PRECISION block at the end of this series.**

Every figure below was predicted before the run (`docs/plans/speedtest1-boot-predictions.md`,
committed `c62aeb3019fe`). Control `k800` returned 4, zero fault tags in the whole transcript, and
10 of 11 arms completed.

| testset | capability cycles | native cycles | **cycle ratio** | instr ratio (predicted) | CPI cap / native | hash |
|---|---:|---:|---:|---:|---:|---|
| `parsenumber` | 174,709,833 | 130,838,187 | **1.335×** | 1.546× | 3.80 / 4.40 | identical |
| `orm` | 736,453,341 | 623,670,978 | **1.181×** | 1.329× | 3.17 / 3.57 | identical |
| `main` | 2,635,649,345 | 2,170,454,254 | **1.214×** | 1.270× | 3.81 / 3.99 | identical |

**The hashes are identical between the capability and native arms of every testset**
(`0 0e12171d`, `465769 f3699caa`, `112006 38bb59fd`), so the two sides computed the same thing and
the ratio is like for like. `orm` and `main` also match the hashes predicted before the run.
`parsenumber`'s hash is structurally unable to fire — it is identical at sizes 1, 5 and 20 because
its leading field counts result rows and that testset returns none — so that arm is judged on its
instruction count and phase lines, as the prediction said it must be.

**The cycle ratio is BELOW the instruction ratio in all three cases, and that is the finding.** The
capability build executes 1.27–1.55× the instructions and takes only 1.18–1.34× the cycles, because
its **CPI is lower than native's in every arm**. The added capability instructions are cheaper than
this workload's average instruction — they issue in slots a memory-bound workload otherwise wastes.
Quoting the instruction ratio as the overhead therefore **overstates it by 5–16 %**.

**TWO ASYMMETRIES TRAVEL WITH THE CYCLE RATIO AND MUST BE NAMED BESIDE IT.** Neither affects the
instruction ratio, and both favour the baseline, so the cycle ratios above are an upper bound on the
capability ABI's cost rather than a clean measure of it.

*Compressed encodings, and the direction is that **these ratios OVERSTATE the capability overhead**.*
The evidence is a property of the delivered artifacts rather than of a build setting: `file` reports
the baseline as **RVC** and the domain image as not, and they are **926,248 B against 1,684,232 B**,
so the capability image is **1.82×** the size. The capability target has no compressed extension; the
baseline is `-march=rv64imac` and is 44 % compressed encodings.

Measured both ways on `main --size 1`, the instruction ratio moves **0.45 %** — a compressed
instruction still retires as one instruction — while the text moves **18 %** (926,248 B against
1,128,496 B for the same source without `c`). That difference is icache footprint: invisible to an
emulated instruction count, visible in a board cycle count, and **in the baseline's favour**. So the
true capability cost is LOWER than the cycle ratios above, not higher.

It is deliberately NOT changed: `build-ladder-base-fpga.sh` already uses `rv64imac`, so a different
`-march` would make these numbers incomparable with every overhead figure this project has
published. `SPEEDTEST1_BASELINE_MARCH` exists to re-measure it, not to switch it off.

*The granule guard.* `SQLITE_GRANULE_GUARD` is an R-29 workaround present only in the capability arm,
costing +33,660 bytes of `.text` and a branch per granule — in the primitive every timing number is
measured on. Any published ratio has to state its state.

**Clock check, independent of any counter we control.** `main` self-reports `TOTAL 105.255s`, and
2,635,649,345 cycles at 25 MHz is 105.4 s. The two agree to 0.1 %, confirming the 25 MHz core clock
from inside the workload rather than from the device tree.

**What did not run, and why it is not a result.** Arm 11, the `instret` counter probe, was never
reached. The driver hard-stops after any arm producing no `RESULT … retval=` marker, and the
host-binary probe arm emits `BASELINE-PROBE cycle = …` instead. Arm 10 itself returned `rc=0` with
`BASELINE-PROBE cycle = 20349224574`. The stop is a **classifier false positive on a marker format**,
not a failure of the run, and it cost only the last and cheapest arm. The `BASELINE-PROBE` form needs
adding to the classifier's success set before the next boot that uses a probe arm.

### §7g — The CMA module runs on silicon (boot sw54, 2026-09-10)

The CMA merge changed the kernel module's region allocation from `__get_free_pages` to
`dma_alloc_pages`, and **that path is not gated on `CONFIG_CMA`**: it runs for every region on every
target, the board included, where no CMA area exists. Until this boot no board image had ever
contained it — the last one predated the merge and shipped the old module, verified in the artifact
(`0` occurrences of `dma_alloc_pages` in the built source against `2` in the package source). The
next measurement boot would have carried it untested, on the path everything depends on.

**It is proven by the control, not by a dedicated arm.** Every ladder rung enters through `lpc`,
which **creates a region** — so `k800` returning its oracle *is* the module's positive control:
allocation went through `dma_alloc_pages` on silicon and produced a working capability. A failure of
the new path appears as a create/map failure *before* any rung result, which is distinguishable from
a rung miscompute.

| | |
|---|---|
| arms | **5 / 5**, every one at its oracle |
| `k800` | **4** — the boot control and the module's positive control |
| region/map failures | **0** |
| fault tags | **none** |
| the built `capstone.ko` | carries `dma_alloc_pages`, and the cpio contains that exact `.ko` — checked in the artifacts, not the source tree |

**What is still not exercised**, and should not be read as covered by this: no `reserved-memory` node
is added and `fpgakernel.config` gains no CMA, so on silicon this remains a pure allocator swap with
no new capability — a region larger than the buddy allocator's 4 MiB still cannot be created on the
board. The CMA half is exercised under emulation only (§7e appendix). And `ioctl_release_region`
decrements `region_n` without rolling back `pre_mmap_offset`, leaking mmap offset space monotonically.

> **SUPERSEDED the next day by §7h**, for both halves of that paragraph. The `reserved-memory` node
> and the `fpgakernel.config` CMA symbols landed on 2026-09-11 and a 130 MiB region now exists on
> silicon, so the sentence above holds for boot sw54's image and for nothing after it. The
> `pre_mmap_offset` leak is fixed in the same change. Read §7h before citing this paragraph.

### §7h — A 130 MiB capability region exists on silicon (boot sw55, 2026-09-11)

The board kernel now compiles CMA in (`configs/fpgakernel.config`) and the device tree reserves
256 MiB at `0xAC000000` carrying `linux,cma-default` (`configs/caplifive.dts`). **This is the first
capability region above 4 MiB on any target other than emulation, and the ceiling it clears has been
in place for the whole project.**

| arm | size | result |
|---|---|---|
| `k800` (control, first in the boot) | — | **retval 4**, 4,499 cycles, 53,406 ran, 1,089 instret |
| `bigregion` | 4 MiB | created, mapped, first+last byte round-tripped |
| `bigregion` | 8 MiB | created, mapped, first+last byte round-tripped |
| `bigregion` | **130 MiB** | created, mapped, first+last byte round-tripped |

**4 / 4 arms**, zero `Oops`/`BUG:`/`WARNING:` counted across each allocation, no fault tags. The
control ran first and passed, so the boot carries a verdict at all — it fails roughly one boot in
five and a failed control voids everything after it.

**The reservation is verified by SIZE, not by existence**, which is the check the whole design turns
on: `CONFIG_CMA_SIZE_MBYTES` defaults to **16 on non-x86**, so a *rejected* device-tree node leaves a
quiet 16 MiB default area behind, under which a small arm passes and a large one fails and the log
still shows a CMA line. The kernel's own lines, scoped to this run's `load_image` rather than to the
console's replay of the previous boot:

```
Reserved memory: created CMA memory pool at 0x00000000ac000000, size 256 MiB
OF: reserved mem: initialized node linux,cma@ac000000, compatible id shared-dma-pool
OF: reserved mem: 0x00000000ac000000..0x00000000bbffffff (262144 KiB) map reusable linux,cma@ac000000
Memory: 693668K/985928K available (… 262144K cma-reserved)
```

**Why the 130 MiB arm settles the mechanism without a failing board arm beside it.** The buddy
allocator's largest block is `MAX_ORDER 10` × 4 KiB = **4 MiB**, and the silent fallback area is
16 MiB; 130 MiB is 32× the first and 8× the second, so that allocation cannot have come from either.
The matched failing arm exists too, but under emulation: at 8 MiB with no CMA area the create fails,
and with `cma=256M` on the same image it succeeds (§7e appendix). Those four QEMU runs are
`/tmp/capstone/bigregion-{4194304,8388608,8388608-cma=256M,136314880-cma=256M}.log`, all of them
taken AFTER the module rebuild at 01:07:23 that put `dma_alloc_pages` into the guest — which matters
because an earlier arm failed on a stale module that had no CMA path at all, and a failure from THAT
is not the matched arm. The no-CMA arm carries its own control inside the log: `CmaTotal: 0 kB` and
`0K cma-reserved`, so the area really was absent rather than merely unrequested. What the board arms
do NOT separately measure is *which* allocator served the 4 MiB arm — it sits exactly at the buddy ceiling
and either could have — and that is why it is present as a probe control rather than as evidence.

**The domain's own memory does NOT come from CMA — now observed, not only derived.** The question
mattered because if the capability arm's working set sat in the CMA area while the native baseline's
did not, the two arms of every pair in §7k would differ in DRAM placement. The source answer is that
`ioctl_create_dom` allocates with `GFP_HIGHUSER | __GFP_ZERO` (`module/capstone.c:136`), which lacks
`__GFP_MOVABLE` (`gfp_types.h:334`), so `gfp_migratetype()` returns `MIGRATE_UNMOVABLE` and
`ALLOC_CMA` is never set (`page_alloc.c:3371-3375`) — both CMA paths are gated on that flag. Measured
under emulation with a 256 MiB area present and default:

```
cma: Reserved 256 MiB at 0x00000000f0000000          area = 0xf0000000 .. 0xffffffff
Domain memory region vaddr = ff60000081680000, paddr = 101880000
CmaFree: 260096 kB before the domain, 260096 kB after
```

**That log line no longer says "region", as of module commit `a185b65` the same day.** It reads
`Domain block (buddy, NOT a capability region) vaddr = ..., paddr = ...`. The excerpt above is kept
verbatim because it is what that run printed, but anyone reproducing it should grep for the new
wording — searching for the old one now returns nothing, and an absence with no mechanism behind it
is the trap this project keeps paying for. The rename exists precisely because calling this block a
"region" produced a retracted claim: six capability-region base addresses in the CMA range were read
as the domain's own memory having moved there.

`0x101880000` is **24 MiB above the top of the area**, and `CmaFree` does not move by a single
kilobyte across a domain creation whose block is at least 256 KiB. What DOES come from CMA is the
region allocation (`dma_alloc_pages`) — on the board those show as `BASE:AC0xxxxx` tags inside the
reserved range. So the split is: **regions from CMA, domain code/heap/stack from the buddy
allocator**, and the SQLite arena is a static array inside the latter.

`linux,cma-default` is load-bearing rather than decorative. The module registers `region_dev` with
`platform_device_register_simple(…, NULL, 0)`, so `dev->of_node` is NULL, `dev->cma_area` is never
assigned, and `dma_alloc_contiguous` falls through to `dma_contiguous_default_area`
(`kernel/dma/contiguous.c:313-333`) — which only a node carrying that property ever sets
(`:430-431`). Without it the node reserves memory nothing on this system can reach.

### §7i — The domain's instruction count is measurable on silicon, and it matches the emulator (boot sw57, 2026-09-11)

Every "domain CPI" in this document before today divided **board cycles by an emulator instruction
count**, because no board image reported the domain's own `minstret`. The instrumented image had
never booted. Boot sw57 ran it: control first, then seven arms ascending, **8/8, zero failures,
every verification hash equal to its prediction and to the plain image's**.

| testset | predicted `instret` | board `instret` | delta | relative |
|---|---:|---:|---:|---:|
| star | 59,443,559 | 59,443,629 | +70 | 1.2e-06 |
| parsenumber | 60,938,716 | 60,938,800 | +84 | 1.4e-06 |
| orm | 274,563,761 | 274,563,817 | +56 | 2.0e-07 |
| main | 696,764,734 | 696,765,119 | +385 | 5.5e-07 |
| fp | 933,826,083 | 933,826,300 | +217 | 2.3e-07 |
| cte | 2,019,055,526 | 2,019,055,631 | +105 | 5.2e-08 |
| rtree | 2,420,439,710 | 2,420,440,011 | +301 | 1.2e-07 |

**This is the check that was retracted on 2026-09-11 and is now actually made.** §7k records why the
earlier version was void: sw56 carried no domain instruction count, and the apparent agreement came
from a table that passed the predictions through as if they were readings. Here the two numbers come
from two instruments — QEMU `-icount` and the silicon `minstret` CSR — and agree to between 5.2e-08
and 1.4e-06 on counts up to 2.4 billion. All seven deltas are positive and range 56 to 385
instructions, which is far below one timer tick (~3,780), so it is a handful of instructions in the
invocation path rather than any periodic effect.

**The emulator's instruction counts are sound for this workload.** All seven deltas are positive and
between 56 and 385 instructions on counts up to 2.4 billion — far too small to be a timer tick
(~3,780 instructions), so it is a handful in the invocation path.

**Domain CPI, measured rather than mixed:** star 3.847, parsenumber 3.783, orm 3.416, main 3.833,
fp 4.458, cte 2.985, rtree 3.736.

**`cte` is confirmed as a real effect, not a bad prediction.** It is the only pair in §7k whose
measured cycle ratio exceeds its instruction ratio (1.166 against 1.141), and the two readings were
indistinguishable without this boot: the tick correction makes the gap worse, and the CPI route is
closed algebraically because domain-CPI over baseline-CPI *is* cycle-ratio over instruction-ratio.
Its prediction was right to 5.2e-08, so §7k's row stands.

**The denominator question is now arithmetic instead of framing.** With both arms measured on the
board, the instruction ratio can be taken against the baseline's own (ticked) count or against a
tick-free one, and the two differ by the tick:

| testset | vs BOARD baseline `instret` | vs tick-free count |
|---|---:|---:|
| star | 1.2495 | 1.3263 |
| parsenumber | 1.3536 | 1.4412 |
| orm | 1.2740 | 1.3487 |
| main | 1.1973 | 1.2698 |
| fp | 1.2769 | 1.3720 |
| cte | 1.0927 | 1.1407 |
| rtree | 1.3170 | 1.4050 |

Using the board's ticked baseline lowers every ratio by ~6%. That is the §7k tick asymmetry and
nothing else; the right-hand column reproduces the predicted ratios to three decimals, which follows
from the table above rather than being independent of it.

**THE FIRST REPEATABILITY BOUND THIS PROJECT HAS, and it is free.** sw57 measured cycles for the
same seven testsets that sw56 measured, on an image 144 bytes away and with instruction counts
differing by at most **0.00009%** — so essentially all of the cycle difference is machine rather than
program. Nothing in §7f, §7k or §7i bounded run-to-run variation before this; every ratio published
here was a single measurement.

| testset | sw56 cycles | sw57 cycles | delta |
|---|---:|---:|---:|
| star | 228,836,250 | 228,700,875 | −0.059% |
| parsenumber | 230,682,632 | 230,540,552 | −0.062% |
| orm | 937,346,376 | 937,905,097 | +0.060% |
| main | 2,675,472,428 | 2,670,465,463 | −0.187% |
| fp | 4,165,418,923 | 4,163,234,642 | −0.052% |
| cte | 6,048,111,965 | 6,027,440,964 | −0.342% |
| rtree | 9,084,912,260 | 9,042,939,578 | −0.462% |

Range **−0.462% to +0.060%**, spread 0.52 pp, population sd 0.17 pp.

**What it bounds, stated precisely: run-to-run variation AND the 144-byte layout difference
together.** With one pair per testset the two cannot be separated, so this is an upper bound on
repeatability rather than an isolate of it. **The operational consequence is that a ratio quoted to
three decimals is quoting precision nothing here supports — the second decimal is what this bound
carries.**

**A length trend is NOT claimed, and the check is the one that refuted `cte`'s explanation.** Signed
delta against run length gives Pearson r = **−0.885**, which looks like a drift; removing the two
longest arms collapses it to **−0.324**. Two leverage points, not a trend, exactly as with §7k's
CPI correlation. The same test, applied to our own result rather than someone else's.

**One pre-registered control did not transfer and is recorded as void rather than as a pass.**
`instret − mcycle = 39`, which held on all seven arms under emulation, is unobservable on silicon by
construction: `-icount` makes mcycle and minstret the same quantity, so a 39-instruction bracket
asymmetry shows; on the board cycles are real and run ~3.8x instructions, so it cannot be seen. It
neither passed nor failed here.

### §7j — Position does not move this workload, and repeatability decomposes (boot sw58, 2026-09-11)

Run on the **instrumented** image, so for the first time all seven pairs carry **cycles AND
instructions on BOTH arms in one boot** — sw56 had pairs without domain instructions, sw57 had
domain instructions without pairs. **16/16 arms, control passed, zero failures.** This section
supersedes §7k's table as the measurement of record; §7k stands as the first pairing and for the
tick analysis.

**POSITION DOES NOT MATTER, and this is the first comparison with exactly one variable in it.**
`main`'s domain arm ran twice in one boot, at position 8 and again at position 16, same image, same
memory, same allocator provenance:

| | cycles | instructions |
|---|---:|---:|
| position 8 | 2,670,343,266 | 696,765,119 |
| position 16 | 2,670,767,218 | 696,765,119 |
| difference | **+0.0159%** | **identical** |

The instruction counts being bit-identical is what makes the cycle number readable: the same program
demonstrably ran both times. Every earlier attempt at this question carried three confounds at once
(image, position, region provenance) and could not settle it. **It is settled: position is worth
0.016%, which is smaller than run-to-run variation.** Interleaving pairs costs nothing, and the
positional caveats attached to earlier cross-boot comparisons can be dropped.

**THE DOMAIN'S INSTRUCTION COUNT IS FULLY DETERMINISTIC.** All seven arms returned instruction
counts **bit-identical** to sw57's — not close, equal, across 59 M to 2.4 G instructions and two
separate boots. That is a stronger instrument check than any pre-registered falsifier asked for.

**REPEATABILITY DECOMPOSES, and the old bound was mostly not repeatability.** §7i bounded
run-to-run variation and a 144-byte layout difference together at ±0.462%, because one pair per
testset could not separate them. sw58 separates them: it re-measures the **same** images sw57 and
sw56 used, so its deltas are run-to-run alone.

| comparison | observations | range | \|max\| | sd |
|---|---:|---|---:|---:|
| **same image**, different boot (sw58 vs sw57 domain, sw58 vs sw56 baseline) | 14 | −0.065% to +0.040% | **0.065%** | **0.027 pp** |
| different image (+144 B), different boot — §7i's bound | 7 | −0.462% to +0.060% | 0.462% | 0.171 pp |

**6.4x apart. The layout difference dominated the old figure; genuine run-to-run variation is a
sixth of it.** So §7i's "upper bound, not an isolate" caveat was exactly right, and this is the
measurement that isolates it.

**Consequence for how many digits may be quoted, which cuts the other way from §7i.** A ratio pairs
two single measurements, so within one image it carries about 0.027 pp — **±0.0003 on a ratio near
1.2, not ±0.0021.** Three decimals ARE supported for a ratio measured within one boot on one image,
which is what §7j's table is. §7i's two-decimal rule was correct for the bound then available and is
too conservative for this measurement. **It still applies unchanged to any comparison ACROSS
images**, where 0.171 pp is the right figure.

**The seven pairs:**

| testset | domain cycles | baseline cycles | cycle ratio | instr ratio | domain CPI | baseline CPI |
|---|---:|---:|---:|---:|---:|---:|
| star | 228,711,030 | 182,914,247 | 1.2504 | 1.2494 | 3.848 | 3.845 |
| parsenumber | 230,632,786 | 181,904,586 | 1.2679 | 1.3535 | 3.785 | 4.040 |
| orm | 938,018,036 | 790,674,212 | 1.1864 | 1.2740 | 3.416 | 3.669 |
| main | 2,670,343,266 | 2,193,564,038 | 1.2174 | 1.1974 | 3.832 | 3.770 |
| fp | 4,162,524,273 | 3,349,560,200 | 1.2427 | 1.2767 | 4.457 | 4.580 |
| cte | 6,027,572,213 | 5,186,457,627 | 1.1622 | 1.0927 | 2.985 | 2.807 |
| rtree | 9,042,959,076 | 7,646,394,787 | 1.1826 | 1.3169 | 3.736 | 4.160 |
| **TOTAL** | 23,370,760,681 | 19,595,469,697 | **1.1930** | | | |

Instruction ratios here use the baseline's own **ticked** board count; against a tick-free count they
are 1.3263 / 1.4412 / 1.3487 / 1.2698 / 1.3720 / 1.1407 / 1.4050. The denominator question is §7i's
and is unchanged by this boot.

**The tick model holds on a third boot**, six of seven arms inside the pre-registered
0.01500–0.01520 band. `cte` is outside again at 0.014992, the same arm and the same direction as
sw56 — which is consistent with it being the emulated-tick subtraction artefact already identified
rather than anything new.

### §7k — speedtest1 on capability silicon vs native, SEVEN testsets, same boot (boot sw56, 2026-09-11)

**SUPERSEDED AS THE MEASUREMENT OF RECORD BY §7j.** sw58 re-ran these seven pairs with BOTH arms
instrumented, which sw56 could not do — its domain arms report cycles only. Cite §7j for the pair
ratios. This section keeps its value as the first pairing on silicon, as the source of the four
named asymmetries, and as where the periodic-tick analysis is derived.

**Pair ratios here carry three decimals; a comparison with another boot carries two — see the
PRECISION block at the end of this series.**

**IMAGES, added 2026-09-12 — this section cited its arms by label only, like §4g.2 did.** Read out
of sw56's own log: domain `speedtest1_seven.dom` = **`49994ed31852`**, native
`speedtest1_baseline` = **`072595ff0866`**, host **`db0c9f388980`**. **These are the images a bridge
arm must re-run unchanged**, and without them in the record no future bridge could be checked
against it — which is exactly how sw59 came to be reported as a bridge it was not (see §4g.2).
**Trip hazard, and it has already caught one boot:** the `speedtest1_baseline` currently staged in
the overlay is `24cb59fa7dbfb8fb`, which is cell ② — the **lookaside** build, not this one. Read
both hashes back from the overlay *and* the target dir immediately before a bridge boot and require
`49994ed31852` / `072595ff0866`, or the boot is void before it starts.

Same bitstream as §7f, `caplifive_r25r26r27_66c4e7517`, deliberately: seven testsets on the *same*
silicon as the three already published is worth more than newer silicon on a result that could not be
compared with sw52. 15 arms, 7 pairs, zero failures, `k800` control passed at both ends of the boot.
Floating point and rtree are restored (`SQLITE_FULL=on`), which is what takes the runnable set from
three testsets to seven. Every pair's verification hash was identical between the two arms under
emulation on the delivered artifacts.

| testset | capability cycles | native cycles | **cycle ratio** | instr ratio (predicted) | native CPI |
|---|---:|---:|---:|---:|---:|
| `star` | 228,836,250 | 182,846,119 | **1.252×** | 1.326× | 3.844 |
| `parsenumber` | 230,682,632 | 182,023,238 | **1.267×** | 1.441× | 4.043 |
| `orm` | 937,346,376 | 791,058,884 | **1.185×** | 1.349× | 3.670 |
| `main` | 2,675,472,428 | 2,193,595,600 | **1.220×** | 1.270× | 3.769 |
| `fp` | 4,165,418,923 | 3,350,136,929 | **1.243×** | 1.372× | 4.581 |
| `cte` | 6,048,111,965 | 5,186,592,912 | **1.166×** | 1.141× | 2.807 |
| `rtree` | 9,084,912,260 | 7,646,977,018 | **1.188×** | 1.405× | 4.161 |
| **total** | **23,370,780,834** | **19,533,230,700** | **1.196×** | 1.290× | 3.681 |

**The spread is the new result.** §7f had three testsets and a 1.181–1.335 range; seven give
1.166–1.267 on cycles and 1.141–1.441 on instructions. `cte` is the only pair whose measured cycle
ratio EXCEEDS its predicted instruction ratio (1.166 against 1.141), and it is also much the
lowest-CPI arm at 2.807 — and it stays unexplained after
the obvious hypothesis was tested and failed.

*The hypothesis and why it does not hold.* §7f's own mechanism is that the capability arm's extra
instructions issue in slots a memory-bound workload wastes; `cte` is the least memory-bound arm, so
it should have the fewest spare slots and the smallest advantage. That predicts
`cycle ratio ÷ instruction ratio` falling as native CPI rises. Across the seven arms Pearson r is
−0.727 — but **remove `cte` and it collapses to −0.278**. The trend is the point it was meant to
explain, which is a single leverage point and not evidence. The remaining six arms show no such
relation.

*What could still settle it, and what cannot.* Correcting for the tick makes `cte` worse, not better:
it raises every measured cycle ratio, taking `cte` from 1.166 to roughly 1.23 against its 1.141
predicted. The CPI route is closed algebraically — domain CPI over native CPI IS cycle ratio over
instruction ratio, so it cannot supply independent evidence about the same discrepancy. That leaves
two possibilities, a real effect or an error in the *predicted* domain instruction count for this one
testset, and **with no board-side domain instret they are indistinguishable**. The instrumented
domain image is the only thing that separates them.

**THE `instr ratio` COLUMN IS A PREDICTION, NOT A MEASUREMENT — sw56 carries no domain instruction
count.** The domain marker is `SPEEDTEST1-CYCLES <n> HIGHWATER n/a HEAP 2097152 DROPPED 0 RC 0`,
cycles only; `instret` appears once in the boot, in the `k800` control rung. Those figures are QEMU
`-icount` counts measured on the delivered artifacts. A `speedtest1_instret.dom` image exists and is
waiting on a boot of its own; until it runs, no statement of the form "board instructions agree with
emulated instructions" is supported for the domain arm. (An earlier version of this claim was
retracted on 2026-09-11: the apparent agreement came from a table that carried the predictions
through as if they were readings.)

**A THIRD ASYMMETRY, AND IT POINTS THE OPPOSITE WAY FROM THE TWO IN §7f.** The native arm is an
ordinary Linux process and is ticked at 100 Hz throughout; the capability arm is not ticked at all.
`handle_interrupt` (`sbi_capstone.c:1856-1861`) answers `IRQ_M_TIMER` by clearing `MTIP` in `mie` and
setting `STIP` in `mip`, and `mie.MTIP` is re-armed only by an `SBI_EXT_TIME_SET_TIMER` call from
S-mode (`:1772-1775`) — which Linux cannot issue while it is not running. So a domain arm takes at
most one machine timer interrupt and then executes tick-free for the rest of its run, up to 363 s for
`rtree`.

Measured: the native arm's board instruction count runs ~6 % above its emulated count, and the excess
tracks CYCLES rather than instructions — **3,745 to 3,787 instructions per tick across seven arms
spanning a 44-fold range of durations**, where the same excess expressed per instruction ranges over
4.39 % to 7.45 %. At 25 MHz and `CONFIG_HZ=100` that is one tick per 250,000 cycles.

So §7f's two asymmetries make the native arm look FASTER and overstate capability cost; this one
makes it look SLOWER and understates it. They are named separately rather than netted, because
netting estimates of different precision produces a number with no error bar and a lot of authority.

*What the tick would be worth if it were removed*, and this column is an ESTIMATE resting on an
assumption that is not measured — that the tick handler's CPI equals the workload's. An interrupt
handler runs cold-cache with a different instruction mix, so treat the direction as established and
the magnitude as indicative:

| testset | tick as % of native cycles | cycle ratio, tick-adjusted |
|---|---:|---:|
| `star` | 5.78 % | 1.328× |
| `parsenumber` | 6.08 % | 1.349× |
| `orm` | 5.54 % | 1.254× |
| `main` | 5.71 % | 1.294× |
| `fp` | 6.93 % | 1.336× |
| `cte` | 4.20 % | 1.217× |
| `rtree` | 6.26 % | 1.267× |
| **total** | **5.54 %** | **1.267×** |

**Two denominators are defensible and mixing them is not.** User work against user work (both arms
tick-free) and whole machine against whole machine (both as they actually run) are each honest
questions. Putting the board's native instruction count in a denominator while the capability
numerator stays an emulated count compares a ticked machine against an unticked one and calls the
difference capabilities. Which of the two the paper wants is a framing decision, not a measurement.

**A fourth caveat, new with floating point.** Both arms are soft-float — the baseline is
`-march=rv64imac_zicsr`, and its disassembly holds zero hardware FP instructions against a positive
control that finds 6 of 6 in an `-march=rv64imafdc` object — so there is no hardware-FP confound. But
the implementations differ: the baseline resolves `__divdf3` and its siblings from buildroot's libgcc,
the domain from our compiler-rt builtins at `SQLITE_SUPPORT_OPT_LEVEL`. On `fp`, `cte` and `rtree`
those routines may be a large share of the instructions. Same class as the RVC and optimisation
asymmetries in §7f; not yet quantified.

**Unchanged from §7f and still applying:** the RVC asymmetry, the optimisation asymmetry, and the
`SQLITE_GRANULE_GUARD` R-29 workaround present only in the capability arm.

**THE DENOMINATOR IS TEN, AND IT WAS NINE HERE UNTIL 2026-09-11.** This document never stated one;
it was derived from the paragraph below, which named two exclusions beside seven results. **The
omission was the claim.** `speedtest1.c` defines eleven `testset_*` functions, of which `debug1` is
self-described as "a testset used for debugging speedtest1 itself", leaving **ten benchmarks**. The
count was never taken from the source — it came from an early blocked-testset table that omitted
`trigger`, and it propagated for a month.

**What does not run, and why — three, not two.**

`json` needs a 6 MiB arena against a 4 MiB ceiling — the arena is a static array in the domain's
globals storage and `__get_free_pages` tops out at order 10 on this kernel (`MAX_ORDER` is 10 and
INCLUSIVE from Linux 6.4; `CONFIG_ARCH_FORCE_MAX_ORDER` is unset) — and it independently triggers the
S-14 pre-entry fault.

`app` enters and then takes a capability access 8 bytes off 16-byte alignment. Root-caused: SQLite's
`exprDup` sub-allocates `Expr` nodes out of one byte buffer in 8-byte steps (`ROUND8`), so a node
lands 8 mod 16 and the first capability-typed field stored into it faults. That is a **porting-cost
result** in its own right — a structure packed for an 8-byte world, addressed by a capability that
needs 16 — and it is the same family as the R-29 granule guard.

**`trigger` is broken in SQLite 3.53.3 itself and cannot run anywhere.** It was never tried until
2026-09-11, and it fails identically on the capability domain and on a stock native build of the same
source: `SQL error: no such table: t1`. The cause is in the benchmark, not in either platform —
`testset_trigger` creates `z1`, `z2` and `t3`, then its insert loop writes to `t%d` for `jj` 1..3,
i.e. `t1`, `t2`, `t3`. `CREATE TABLE t1` appears **nowhere in the file** (grep count zero); the first
two tables were evidently renamed to `z1`/`z2` without the loop being updated. So the reachable
maximum is **nine of ten**, and the tenth is an upstream defect rather than a capability limitation.
Stated for the version we pin; no claim is made about later releases.

#### TIMING — every silicon figure in this document was measured on a bitstream that does NOT meet timing, and a pre-registered criterion for that was never applied

Raised by the synth lane 2026-09-11 while handing over the R-30/R-31 bitstream. It belongs here
rather than in that handover, because it is not about that bitstream.

**The resident bitstream fails timing, and always has.** `caplifive_r25r26r27_66c4e7517.bit`:
**WNS −12.425 ns**, **102,508 of 174,960 failing endpoints**, `Timing constraints are not met.`
Every §7 row — §7a through §7k — was measured on it.

**A criterion for exactly this was pre-registered and then not applied.** `RATE-RULE.md`, quoted in
`ISSUES.md:234`:

> *"WNS non-negative makes the S-07 validation unconditional; negative means **everything measured
> on this bitstream needs re-reading**."*

It came back negative. The registry already records, for S-07, that it "was never applied". The
wording is general — *everything measured on this bitstream* — and it has not been applied to the
rest of the corpus either.

**What this does and does not mean, because the distinction decides how to read every row above.**
A timing-failing design is not wrong everywhere; it is wrong *intermittently and data-dependently*.
So it does not invalidate a number, it removes the guarantee that the number is reproducible for
reasons intrinsic to the design. That matters most for exactly the things this project measures:
the run-to-run spread quoted in PRECISION, and any single-draw result. It matters least for
instruction counts, which are architectural and were shown bit-identical across boots in §7i.

**And it is the same hazard the silicon investigation is trying to characterise** — intermittent,
data-dependent misbehaviour is indistinguishable, from a board log, between "a marginal path" and
"the defect under study". That is the strongest form of the concern and is why it is recorded rather
than noted.

**It is NOT a reason to prefer the resident bitstream over the R-30/R-31 one.** They are
timing-identical: `1bfff7776` reports the same −12.425 and the same 102,508 failing endpoints, and
the synthesis row records the pair as *"identical"*. Refusing the flash on timing grounds would keep
us on a bitstream with the same timing and without the fix. The pre-registered range −15.3 … −11.7
answered *"did the two operators move timing"* — cleanly, no — and was never capable of answering
*"is this flashable"*; the synth lane says plainly that they reported it as PASS without separating
those, and that is the right correction to have on the record.

**THERE IS A SECOND, BLUNTER CRITERION, AND IT IS IN THE SYNTHESIS SCRIPT, NOT IN `docs/`.**
`corev_apu/fpga/scripts/run.tcl` says, in as many words:

> `WNS <  0  -> DO NOT FLASH. Restore retiming or lower the clock, and say so.`

Recorded because this lane asserted to the lead that *"the repo doesn't say that"*. It does. The
search behind that claim covered `capstone/docs/` and never reached the synthesis scripts — a
conclusion drawn from a filtered view, which is the failure mode this project has a standing rule
about.

**Its scope, which is what decides whether it binds the R-30/R-31 flash.** The text appears TWICE in
`run.tcl` at `s12-ldc-rolling-filter` — `:93-99`, added by `1fc34e158` (2026-08-18) when retiming was
set **false**, and `:109-114`, added by `a3dbae618` (2026-08-19) when it was set back **true**. Both
are clauses of the retiming-OFF decision: `:93-95` reads *"If this design depends on it to meet
50 MHz, **disabling** it yields negative slack"*, and `:111-112` states the condition outright —
*"When off, this is an ACCEPTANCE CRITERION and not optional"*. Retiming is **on**
(`run.tcl:115`, `RETIMING true`), on the resident revision and on the one awaiting flash alike.

**And at the revision actually in the bitstream, the rule is not present at all.**

    git show 1bfff7776:corev_apu/fpga/scripts/run.tcl | grep -c 'DO NOT FLASH'   ->  0
    git show 1bfff7776:corev_apu/fpga/scripts/run.tcl | grep    RETIMING         ->  true   (:87)
    1fc34e158 / a3dbae618 ancestors of 1bfff7776?                                ->  NO / NO
    merge-base(s12-ldc-rolling-filter, 1bfff7776)                                ->  7e4dc440ff72

The rule commits are 2026-08-18/19; `1bfff7776` is 2026-09-10 on a line that never carried them.
The same holds for the resident `66c4e7517`.

**None of which makes the flash safe — it makes it NEUTRAL.** −12.425 ns at 50 MHz is a large, real
violation, and the RTL lane is right that no build in the eleven-build series (−10.629 … −16.400)
has ever met `WNS >= 0`, the one running the board included. Their argument was never *"run.tcl
forbids this flash"*; it was that after the 2026-09-08 census retraction **no criterion licenses any
flash on this design, the resident bitstream included** — and they themselves concede the flash
*"holds the timing risk constant rather than raising it."* That is an objection to operating the
board at −12.4 ns at all. It is the lead's call rather than a discriminator against this bitstream,
and the lead has ruled it by authorising this reflash directly.

**WHAT SURVIVES THE SCOPE CORRECTION — raised by the RTL lane, and it is the sharper form of the
concern.** `run.tcl` states a READINESS bar twice, and unlike the do-not-flash branch it is not
confined to the retiming-off case:

> `:100`  *"'Synthesis completed' is not the bar. Ready = synthesis has RUN and CLOSED TIMING."*
> `:114`  *"Either way: ready = synthesis has RUN and CLOSED TIMING. 'Completed' is not the bar."*

`:114`'s *"Either way"* is genuinely ambiguous — it can read as spanning the two WNS branches
directly above it, or as spanning the retiming on/off choice the paragraph is about. Stated as
ambiguous rather than resolved in the direction that suits the flash. On **either** reading the bar
reaches this build, because this build has not closed timing.

**AND IT CONTRADICTS `CLAUDE.md`, which carries the weaker version:** *"a hash is ready when
synthesis has RUN, not when the checks pass"* (`CLAUDE.md:310-311`) — no closed-timing clause. The
lead's own file states the rule without the clause, and that weaker version is the one consistent
with every build this project has shipped. **Which is meant is the lead's to settle; neither file has
been edited by a lane over it.**

Note what this does *not* change: the readiness bar has never been met by any build in the series,
the resident bitstream included. So it is the same objection as the RTL lane's, restated one level
up — an argument about operating this design at all, not a discriminator that separates the pending
bitstream from the one already flashed.

**What would settle it** is a timing-clean build, which is a synthesis question and not a
measurement one. Until then: quote §7 rows with this caveat attached, prefer instruction counts to
cycle counts where a claim can be carried by either, and treat any single-draw cycle figure as
carrying an unquantified intermittency term on top of the spreads in PRECISION.

#### CONFIGURATION — every speedtest1 figure in the §7 series was measured with SQLite's LOOKASIDE POOL OFF, and nobody chose that

**This is not a defect in the numbers. It is a statement about which SQLite they describe**, and it
has to be read before any of them is placed beside a result from another system.

**How it happened.** `build-sqlite-silicon.sh:1003-1006` does not own the define list — it harvests
it, as **text**, out of `build-sqlite-capstone.sh`:

```
_blocks='/^SQLITE_DEFINES=(/,/^)/p'
SQLITE_DEFINES=$(sed -n "$_blocks" "$SCRIPT_DIR/build-sqlite-capstone.sh" \
                 | grep -oE '\-[DU][A-Za-z0-9_]+(=[^ ]*)?' | tr '\n' ' ')
```

The array it reads carries `-DSQLITE_DEFAULT_LOOKASIDE=0,0`. The override that turns the pool on
sits **outside** that array (`build-sqlite-capstone.sh:158-160`), deliberately — an in-array shell
expansion is copied *literally* by the six text harvesters and reached `dev` once, breaking every
silicon domain with `use of undeclared identifier '$'`. So the placement is correct and the
consequence was unintended: the harvest can only ever yield `0,0`.

**Both arms were affected, which is what makes the ratios survive.** The native baseline had no way
to carry lookaside at all until 2026-09-11 — `build-speedtest1-baseline.sh` harvests the same block
and its compile line had no extra-defs hook. So the domain arm and its baseline were *both*
lookaside-OFF. **The pair ratios in §7f and §7k are therefore internally consistent and stand as
measured; what they are ratios OF is a configuration SQLite does not ship.**

**Why that distinction matters outside this document.** Lookaside is a small-allocation cache above
memsys5; with it off, every small allocation goes to memsys5 instead. Any claim about *where SQLite's
allocations go* is a different claim under the two settings — and the project's CheriBSD comparison
measures SQLite **as it ships, lookaside ON**, with a headline that counts slots returning to a pool
free list. That figure requires the pool to exist. **A lookaside-OFF silicon row and a lookaside-ON
CheriBSD row must not be blended into one story**, and neither is wrong for saying so.

**Fixed on both sides as of `df3c1944b47d`**, so the configuration is now a choice rather than an
accident: `SQLITE_LOOKASIDE` reaches the baseline through the same idiom the feature defines use,
and the domain takes `DOMAIN_EXTRA_DEFS='-DSQLITE_DEFAULT_LOOKASIDE=1200,40'` (verified by running
it — image `ccb73bc08db39990` reports `Successful lookasides: 25010`, not by reading the script).
**Any new row must state which setting it used.** The rows above this block were taken with the pool
OFF. **The first lookaside-ON silicon rows exist since 2026-09-14** (§7q: boot sw74's baseline and
sw75's cell 5 at size 1; boot sw77's `main --size 20` pair at 1.1937 against the OFF pair's 1.1940) —
the pool moves both arms by about 2 % and the ratio by 0.0003 at that size.

### §7l — The overhead ratio is size-robust, and the workload scales super-linearly (emulated, 2026-09-11)

**Every silicon number in §7f–§7k is at `--size 1`, and speedtest1's own default is 100.** That
makes our absolute figures incomparable to published work, which is the external collaborator's
point and a fair one. Before spending an eight-hour board pair on the default, the question worth
answering off-board was the cheaper one: *does the ratio we already publish depend on size?*

It does, slightly, and in the direction that makes the capability arm look better.

| | domain | baseline | instruction ratio |
|---|---:|---:|---:|
| `main --size 1` | 696,846,378 | 548,768,448 | **1.2698** |
| `main --size 20` | 17,755,282,312 | 14,150,699,286 | **1.2547** |

Emulated under `-icount shift=0`, so these are instruction counts. Both sizes hash equal to a
native oracle built from the same define set (`111130 1e792c9d` and `3807866 2738af78`), `DROPPED 0`.

**Emulator provenance.** Every count in this section ran on a `qemu-system-riscv64` built 2026-09-11
15:18 with `capstone-qemu` HEAD at `cabc953e58` (per the submodule reflog) — possibly already carrying
the fault-path diagnostics that landed as the merge `656cc034899f` at 15:33. The pin has since moved to
`deb7d757565d`. Across the whole range the changes are fault-path diagnostics and `cap_rev_tree.c`;
these arms fault zero times and execute zero `mrev` (verified with a positive control on the shipping image), so the counts should be
unaffected by the bump — recorded as *should*, not as measured.

**All four counts come from the SAME two binaries**, and that is load-bearing rather than tidy. The
first version of this comparison put today's 128 MiB-arena arms against the size-1 arms from the old
1.75 MiB static-heap build — which differ in memsys5 buddy-tree depth as well as in row count, so
the pair had two variables and the ratio movement could have been either. Re-measured on the new
binaries, size 1 gives **1.2698**, reproducing §7k's tick-free column to four decimals. The arena
change itself costs +0.012 % on the domain arm and +0.008 % on the baseline. **So the −1.19 %
movement is size, and only size.**

**Repeatability of an emulated count, measured rather than assumed.** The size-20 baseline arm was
run twice: 14,150,697,439 then 14,150,699,286, agreeing to 1.3e-7 relative. icount here is very
nearly but *not* bit-exactly deterministic. At ~1e-5 pp on the ratio this is four orders of
magnitude below the movement being reported, so the finding stands — but "the repeat is exact" was
written once in a draft of this section and would have been wrong.

#### The scaling law has curvature, and a two-point fit does not see it

The board-time estimate rests entirely on how the workload scales, so it was measured at four sizes
rather than extrapolated from two. The **baseline** arm carries this: it emulates ~6× faster than
the domain arm, which makes the measurement affordable.

| size | baseline instructions | × size 1 | predicted from the 1→20 exponent | error |
|---:|---:|---:|---:|---:|
| 1 | 548,768,448 | 1.00 | — | — |
| 20 | 14,150,699,286 | 25.79 | — | — |
| 50 | 40,505,714,995 | 73.81 | 38,236,033,773 | **+5.9 %** |
| 100 | 90,025,541,852 | 164.05 | 81,103,098,762 | **+11.0 %** |

The exponent is **1.0848** fitted 1→20 and **1.1075** fitted 1→100. Index maintenance is the
expected mechanism. The size-100 baseline arm verifies against the native oracle
(`23674002 573a4409`) in 157 s of emulation.

#### What this means for a size-100 board pair

At 25 MHz, from the measured silicon size-1 cycles of §7k (domain 2,675,472,428; baseline
2,193,595,600), scaled on the measured curve with size-1 CPI held constant:

| | domain | baseline | pair |
|---|---:|---:|---:|
| size 20 | 0.76 h | 0.63 h | **1.39 h** |
| size 100 | 4.79 h | 4.00 h | **8.79 h** |

**CPI is the one unknown left and it scales those hours linearly.** A 128 MiB working set on this
core will miss where a 1.5 MiB one hit, and nothing measured so far constrains by how much; QEMU
models it not at all. At 1.5× the size-1 CPI the pair is 13.2 h, at 2× it is 17.6 h. Any stage
timeout for a size-100 arm has to be set against the upper end, not the estimate.

#### What may and may not be claimed from this

**May:** the overhead ratio this project publishes is approximately size-invariant over a 20× range,
and `--size 1` is its *pessimistic* end. A size-100 measurement would confirm the ratio and apply a
correction of roughly two percent in the capability arm's favour — projected 1.2467, which the
domain arm at size 100 would replace with a measured number.

**May NOT:** that any of this is a silicon result. These are emulated instruction counts. Native CPI
for `main` is 3.769 and the capability arm's 3.840, so cycles and instructions part company on
hardware — an emulated instruction ratio cannot stand in for a measured cycle ratio, and the case
for the size-100 boot is comparability with published work rather than a correction to what we
assert.

**Precision.** These are deterministic counts to 1.3e-7, not silicon measurements, so the §7 PRECISION
block does not govern them; the ratios above are quoted to four decimals because the counts support
it. Any comparison of one of these against a *silicon* figure is a cross-instrument comparison and
gets two decimals at most.
#### PRECISION — how many digits any figure in the §7 series may be quoted to

**There are two regimes and they differ by a factor of six. Which one applies depends on what is
being compared, not on which section the number sits in.**

| comparison | what varies | sd | a ratio carries | digits |
|---|---|---:|---:|---|
| two arms within one boot (any pair ratio) | run-to-run only | 0.027 pp | ±0.0003 on a ratio near 1.2 | **three** |
| the same quantity across boots or images | run-to-run **+** layout | 0.171 pp | ±0.0021 | **two** |

Both figures are measured, not assumed. The decomposition is in §7i and §7j: sw57 against sw56
compared the *same workload* on images 144 bytes apart and gave 0.171 pp over seven observations;
sw58 re-measured the *same images* and gave 0.027 pp over fourteen. **The layout difference dominated
the original bound — genuine run-to-run variation is a sixth of it.**

**Every pair ratio in the record therefore supports three decimals**, including §7f's and §7k's. A
pair ratio is domain-arm over baseline-arm — two entirely different programs — so there is no
"two layouts of one program" term in it at all and run-to-run is the whole of the variation. An
earlier version of this block applied the 0.171 pp figure to those ratios and called them two-decimal
figures. That was too conservative, and a rule that was too conservative is relaxed out loud here for
the same reason the ones that were too permissive were tightened out loud.

**Two decimals remain right for comparing the same quantity across boots or images** — §7j's total
of 1.1930 against §7k's 1.1965 is the type case, 0.29 % apart, which is inside the cross-image figure
and outside the same-image one, exactly as it should be for two different images.

**THE PROPAGATION RULE, because three independent instances of getting it wrong happened in one
session, across two lanes.** The sd of a DIFFERENCE and the sd of a RATIO are the same number here,
because both combine two independent single measurements: if one measurement carries σ, a difference
carries σ√2 and so does a ratio. **The tabulated 0.027 and 0.171 are already difference sds. Anyone
reaching for √2 has already been given it.** Applying it a second time inflates the bound by 1.41×
and produces a figure that looks defensibly conservative and is simply wrong.

**These are bounds, not measured error bars.** One pair per testset does not give an error bar, and
the 0.171 pp figure in particular mixes a systematic — the layout difference is per-testset, not
noise — with genuine variation. If anything 0.027 pp is itself conservative for a within-boot pair,
whose two arms run minutes apart sharing thermal and DRAM state, where the fourteen observations
behind it are across boots.

*No conclusion in the record rests on a digit these bounds kill, checked rather than assumed:*
`cte` exceeding its instruction ratio is 1.166 against 1.141, a gap of 0.025; §7f's
cycle-below-instruction finding has gaps of 0.056 to 0.211; §7k's spread runs 1.166 to 1.267,
endpoints 0.101 apart. All clear even the coarser bound by an order of magnitude.

### §7m — THE BRIDGE HOLDS: §7f–§7k carry forward to the flashed bitstream (boot sw63, 2026-09-13)

**This is the arm that was owed, and it is the first time it has actually been run.** sw59 was
reported as the bridge and was not — it ran different images on both arms, which is retracted in
§4g.2. The protocol was §7k's images **unchanged**, one post-flash boot, the `main` pair's ratio
against **1.220** inside the **0.171 pp** cross-boot band.

**The images were verified byte-identical to sw56's after the bake, from both `overlay/` and
`build/target/`** — which mattered, because the overlay was holding the Sep-12 lookaside matrix
builds under the very names the bridge wanted:

| | image | sha256 (16) |
|---|---|---|
| domain | `speedtest1_seven.dom` | `49994ed3185257c6` |
| native | `speedtest1_baseline` | `072595ff0866ac4b` |
| host | `sqlite_host.user` | `db0c9f388980d86c` |

Bitstream `caplifive_r30r31_1bfff7776` — the only variable. Monitor `4274268`, firmware
`f21972371293`. 16 arms: control, seven pairs on §7k's own selector, trailing control.

Both sides are recomputed **from their own absolutes** at full precision. An earlier version of
this table compared sw63's 4-decimal ratio against §7k's *rounded* 3-decimal one, which manufactured
a uniform `+0.05 .. +0.07 pp` offset that was a rounding artefact and not a measurement; and it
marked `fp`, `cte` and `rtree` as having no §7k figure when §7k gives all seven. Both corrected
below — the section understated its own result. (Bench-lane audit.)

| testset | domain cycles | native cycles | **sw63 ratio** | §7k ratio | Δ pp |
|---|---:|---:|---:|---:|---:|
| `star` | 228,660,057 | 182,724,408 | **1.2514** | 1.2515 | −0.013 |
| `parsenumber` | 230,603,162 | 181,901,068 | **1.2677** | 1.2673 | +0.041 |
| `orm` | 937,250,292 | 791,407,931 | **1.1843** | 1.1849 | −0.064 |
| **`main`** | 2,674,517,545 | 2,193,042,052 | **1.2195** | **1.2197** | **−0.013** |
| `fp` | 4,163,178,943 | 3,347,924,554 | **1.2435** | 1.2434 | +0.015 |
| `cte` | 6,046,747,088 | 5,188,753,059 | **1.1654** | 1.1661 | −0.075 |
| `rtree` | 9,083,060,968 | 7,646,127,258 | **1.1879** | 1.1880 | −0.011 |

**All SEVEN pairs agree, worst |Δ| 0.075 pp against a 0.171 pp band**, with **mixed sign** — two up,
five down — which is what noise should look like and what the artefactual uniform `+` concealed.
`main`, the pair the protocol names, is −0.013 pp. **§7f–§7k carry forward to
`caplifive_r30r31_1bfff7776`.**

**The absolutes moved, together and one way.** Every one of the seven domain arms is *faster* on the
new bitstream, by 0.010–0.077 %, and four of the fourteen arms sit just outside §7j's 0.065 %
repeatability bound. That is the protocol's "absolutes move together, ratio holds" branch: a PASS
with a note that the flashed bitstream is uniformly ~1e-3 faster. Recorded so nobody later reads the
0.08 % as noise.

**Gates, all green.** Controls at *both* ends (`retval=4`, cycles 4476 and 4573, `instret=1089`
matching every earlier boot on this bitstream) — §7k had only a leading control; the trailing one
was added here and perturbs no measured arm. **7/7 pairs agree on their verification hash**, so
each pair computed the same answer, not merely the same number of cycles; `main` reads
`111130 1e792c9d…`, the native oracle. `DROPPED 0` on all fourteen arms. `HEAP 2,097,152` on every
arm — the compile-time 2 MiB geometry, which is *why* the next line holds.

**R-33's representability fix was inert here — by CONSTRUCTION, not by demonstration, and the
distinction is one this project keeps paying for.** Every constant on this path is a power of two
(heap 2 MiB, stack 1 MiB, region 64 KiB, hostcall 4 KiB), so the arithmetic says nothing can round,
and the capture duly contains **zero** `not representable` lines. But **that zero carries no
information on its own**: the `pr_info` at `modcapstone/module/capstone.c:279` landed the same day,
sw63 was the first boot to carry it, and it **has never been observed to fire anywhere** — so a
check that has never fired cannot distinguish "nothing rounded" from "the message never reaches the
capture". An earlier version of this paragraph said the boot *proves* the fix inert; it does not,
and saying so was this document's own "a clean result is not evidence until the check is known to
fire" rule being broken in the act of invoking it. (Bench-lane audit.) **Closed 2026-09-13 by boot
sw72:** the line fired once on a `bigregion.user 1419584` arm and zero times on the `4194304` arm of
the same boot, positive and negative control together (§7o), so the zeros above now say what they
appear to say. **[RETRACTED 2026-10-18: sw72's count was taken from dmesg. The line is `pr_info` (modcapstone `capstone.c:306` at d04bd83, `:352` at 8fd1ea1249a9), and the board drivers set `/proc/sys/kernel/printk` to 1 before the first rung (`fpga_driver/run_ladder_perf_fpga.py:201`, since 2026-07-25), so it can never reach the UART capture. So the capture's zeros above still say nothing; the power-of-two argument below is what licenses the comparison.]**

**The positive control is cheap and is owed:** one `--pool`-derived arm, where 1,419,584 rounds by
1,728, shows the line once. After that a zero means something permanently. Until then the correct
reading is that the geometry is identical to §7k's *because the sizes are powers of two*, which is
independently checkable and is what actually licenses the comparison.

**What this does not license.** It re-ties the *ratios*. Cross-boot *absolutes* still belong to the
0.171 pp regime, and three of these seven testsets (`fp`, `cte`, `rtree`) have no §7k ratio recorded
here to compare against — their values are new, not confirmations.

### §7n — BOOT sw64: the size-20 rehearsal FAILED, and it failed at the 128 MiB arena's SHARE, not at entry (2026-09-13)

> **Superseded the same day by §7o.** sw64's stall was reproduced on an exact redraw (sw66), placed in
> the domain's share-entry code by the monitor's own SHA5/SHA6 definitions, and removed by deleting the
> domain's second `delin` (sw68). The "size vs per-image" framing below and the "hung inside the
> share without a cause" reading are the pre-audit picture; read §7o before citing anything here.

**No CPI was measured and no ratio exists.** The rehearsal did not complete. Recorded because the
failure is specific and useful, and because the way it cost 8 hours is a process defect of this
lane's making.

**What ran.** `caplifive_r30r31_1bfff7776`, monitor `4274268`, firmware `cadc8f2c4470`, the manifested
size-100 artifact set (`23da3b126a304585` / `ed54878519b96816` / `7c27697818b0abe0`, verified by hash
from both `overlay/` and `build/target/` after the bake). Control first: **`k800 retval=4`,
cycles 4486, instret 1089** — the boot carries a verdict. Then the `--size 20` domain arm.

**The one genuinely new positive result: a 128 MiB arena is CREATED on silicon.**
`SQ: C2/mkarena` then **`SQ: arena_bytes=134217728`**. Creation of a region that large, as SQLite's
heap, works. §7h had shown a 130 MiB region created and mapped; this shows one created *as the
speedtest1 arena*.

**Where it stopped, read from the monitor's own share trace rather than inferred.** The host prints
each marker *before* the corresponding call, so a printed marker is an attempt, not a success. The
`SHA0..SHA6` sequence (`SHA5` = about to leave M-mode for the domain, `SHA6` = the domain returned)
appears four times:

| block | `SHA1` = `region_cpmp[id]` | ends at |
|---|---|---|
| 1 | 7 | `SHA6` — returned |
| 2 → `share1`, metadata | 0x0B | `SHA6` — returned |
| 3 → `share2`, payload | 0x0C | `SHA6` — returned |
| **4 → `share3`, the 128 MiB arena** | **−1** | **`SHA5`, and no `SHA6`** |

So the monitor handed control to the domain on the arena's share and **never got it back**. That is
why there is no `SQ: G/enter`: the host never reached its own `enter` call at `sqlite_host.c:617`,
because `shared_region_annotated` at `:584` did not return. `SHA1 = −1` is **not** a fault — it means
the region is read from `regions[]` rather than a CPMP slot (`sbi_capstone.c:1749`), and an earlier
reading of it as a failure signature was wrong.

**The driver classified this as an R-16 entry stall, and that label is too coarse.** R-16 is "the
domain never ran". Here the domain *did* receive control, inside the share, and hung there. Those
need different fixes.

> **⚠ CORRECTED 2026-09-13, SAME DAY: THIS IS NOT A SIZE QUESTION, AND THE "2 MiB WORKS"
> COMPARISON WAS A MISCOUNT.** The paragraph here originally offered "size-dependent or per-image"
> and cited §7k's "three shares with a 2 MiB arena" as a working counter-example. **§7k did not have
> three shares.** `share3` is `#ifdef SPEEDTEST1_REGION_ARENA` (`sqlite_host.c:580-587`), and sw56's
> own capture reads `share1=7, share2=7, **share3=0**` — two shares per arm, no region arena at all.
> The same is true of §7m's bridge, sw63. It was a fourth, non-SQLite `SHA` block being read as a
> share. **So there is no known-good point for this path at ANY size, and sw64 was the first board
> exercise of the `REV_SHARED` region-arena share, ever.** The right third option — which the
> original paragraph did not list — is **branch-dependent**.

**The account that fits, and it is not about size.** The host shares the arena `REV_SHARED`
(`sqlite_host.c:584-586`). The monitor **de-linearises it before the domcall**
(`sbi_capstone.c:1396-1399`: `if (cap_type(r) == CAP_TYPE_LINEAR) r = __delin(r);`), so the domain
receives a **NONLIN** capability. The domain then de-linearises it **again**
(`speedtest1_measure.c:722`). On this RTL `DELIN` raises `UNEXPECTED_CAP_TYPE` for any non-LINEAR
operand, and a domain runs with **`mtvec = 0`** — so the fault vectors to pc 0, lands outside PCC and
re-faults forever, silently. `SHA5` then nothing is exactly that shape.

**QEMU cannot see this, by construction.** Its `helper_csdelin` was patched to return early when the
capability is already NONLIN, so a double de-linearise is silent under emulation and fatal on
silicon — which is why every emulated run of this configuration is green.

**The source carries the contradiction that let it ship.** `speedtest1_measure.c:705` says the
REGION_ARENA grant "arrives already-NONLIN from a REV_SHARED share, where the delin is redundant";
`:713`, *inside that branch*, says "The grant arrives LINEAR". The monitor settles it for `:705`.

**Nothing on the SHA5→SHA6 path scales with size**, which is the other half of why the size framing
was wrong. The only length-bounded loop in the monitor is the reclaim fill, gated on
`cap_type == UNINIT` and sitting *before* SHA3/SHA4/SHA5 — all of which printed. The domain side is
three O(1) instructions. No constant was found that 134,217,728 exceeds and 2,097,152 does not.

**Still N=1 and still an account rather than a reading.** The discriminator is **not** a size sweep:
an `--arena N` ladder shares `REV_BORROWED` (`sqlite_host.c:601`), which the monitor does *not*
de-linearise, so it exercises a path that cannot reproduce this fault and would return a clean sweep
proving nothing. The cheap discriminator is one arm with a trap vector installed
(`INTERP_DOMAIN_MTVEC=1`), which converts the silent re-fault into a labelled `mcause`/`mepc`.

**HOW THIS COST 8 HOURS, which is the part worth carrying forward.** `SQLITE_IDLE_S` was set to
28,800 s deliberately, to protect an arm that is *legitimately* silent for hours — speedtest1's
output goes into the shared region and prints only at the end. That same setting turned a failure
that was decidable in minutes into a full 8-hour timeout. **And the protection that should have
caught it was inert:** `ENTRY_STALL_S=420` was exported, but `ENTRY_STALL_S` is read **only** by
`board-watchdog.sh`, which this driver never started — so it did nothing. The value was copied from
earlier drivers that also never started the watchdog, where it was equally decorative.

**The fix is a separate short gate, not a smaller budget**, because the two requirements genuinely
conflict: reaching `SQ: G/enter` (or a share's `SHA6`) must be bounded in **minutes**, and only after
that should the long idle budget apply. A single idle number cannot serve both, and setting it for
the silent arm is what made an 8-hour loss out of a 3-minute answer.

### §7o — sw64's stall REPRODUCES on an exact redraw and sits in the domain's share entry; the matched pair is built and PROVEN matched (boots sw66 + sw67, 2026-09-13)

**Off-board first, and it moved the question.** Before any board time, three things were settled
under QEMU:

1. **sw65's image runs clean at 128 MiB.** The exact sw65 artifacts (`33399c3629281d88` +
   host `ec5abac09a602404`) with `--kernel-arg cma=256M`, `main --size 1 --verify`: `A/dom-ok …
   F2/share3 → G/enter → H/return`, `RC 0`, `SPEEDTEST1-CYCLES 9867027194`, verification hash
   `112006 38bb59fd…`. So sw65's `sqlite3_initialize refused` (`ENT2:5117BAD3`, a constant that
   carries no SQLite rc) does **not** reproduce off-board. It never could have been checked before
   the boot: the runner's QEMU phase (`run-speedtest1-measure.sh`) passes `cma=` only when
   `SPEEDTEST1_QEMU_EXTRA=cma` is set by hand, so sw65's build ran it without one, the host died at
   `C2/mkarena` ("above 4 MiB this needs a CMA area", `__EXIT_CODE__1`) after the image was already
   written, and the driver staged the image anyway; and `preflight-board-run.sh`'s QEMU-pass-by-hash
   gate (C13) loops over `BAKED_RUNGS` only — an `SQLITE_STAGE_DOMS` image is never checked. **sw65 went
   to the board unexercised.** (A hash trap for the record: the `main --size 1` verification hash
   is `111130 1e792c9d…` for a `SQLITE_FULL=on SQLITE_FLOAT=on` build and `112006 38bb59fd…` for the
   default `off/off` build. Both are correct; they are different programs.)
2. **sw65 was never a matched pair for sw64.** It changed three things at once: the mtvec flag,
   the feature set (sw64's image has rtree and `__extendsfdf2`, i.e. `SQLITE_FULL=on
   SQLITE_FLOAT=on`; sw65's has neither) and the source state (`dev` of 2026-09-13 06:00 UTC,
   thirteen port commits past sw64's build; the module beneath both was `8da1559`). Its result therefore said nothing about sw64's stall — exactly the "measures
   whichever difference you did not intend" failure the debugging rules name.
3. **The real pair, proven rather than asserted.** sw64's build commit was recovered from the
   worktree reflog (HEAD at the build timestamp: `cc55013c2106`), its flags read off the artifact,
   and the same recipe **without** the flag rebuilt on the unchanged toolchain binary reproduced
   sw64's artifacts hash for hash: `sqlite_silicon.dom 23da3b126a304585`, `sqlite_host.user
   7c27697818b0abe0`. Only then was `INTERP_EXTRA_CFLAGS=-DINTERP_DOMAIN_MTVEC=1` added: the pair
   image is **`214b300efd169f03`** (1,861,120 B; `.text` +0x60 with `domain_main` displaced by exactly
   that and every data/bss/gct address identical; one `csrw mtvec` site vs none; host byte-identical). Its licence to be staged is a QEMU size-1 pass at `cma=256M` with the
   oracle hash `111130 1e792c9d…`, `RC 0`. Banked with a manifest at `~/capstone-artifacts/sw64-pair/`.

**Boot sw66 — the exact redraw of sw64 (same artifacts by manifest, monitor `4274268`, module
source `8da1559`; sw64's own bake already carried both, so this is a redraw with no known
difference; `fw_payload` `ce4abf775707` vs sw64's `cadc8f2c4470` — the bake is not
byte-deterministic, the inputs were).** Control first, then the native baseline at `--size 20`,
then sw64's domain image at `--size 20` last.

| arm | result |
|---|---|
| `k800` control | `retval=4` — boot valid |
| native baseline, `main --size 20` | **RETURNED**: `TOTAL 2168.979 s`, verification hash **`3807866 2738af78`** (the size-20 oracle), **`SPEEDTEST1-CYCLES 54,230,566,323`**, `HEAP 134217728`, `DROPPED 0`. This is the size-20 denominator sw64 was meant to buy: 36 minutes on silicon, `TOTAL` = cycles / 25 MHz to four digits, i.e. the port's clock is plumbed and nothing more |
| sw64's domain image, `main --size 20` | **STALLED AT THE SAME POINT AS sw64**: `A/dom-ok, B, C, C2/mkarena, D/mapped, E/share1` (SHA0…SHA6 all present), `F/share2` (SHA0…SHA6), `F2/share3`: `SHA0:1 SHA2:0 SHA3:2 SHA4:1 SHA5:1` — and nothing after. No `SHA6`, no `G/enter`. `RCLM:00000000`; the share trace shows the arena's `:08000000`. Zero `not representable` lines |

**Reading.** Second draw of the same image, same host, same point: **the stall is deterministic for
this image, not a draw.** Where it is, the monitor says itself (`sbi_capstone.c:126-127`): `SHA5` =
"about to leave M-mode for the domain", `SHA6` = "the domain returned from the share entry". So
the core hangs **inside the domain's share-entry execution for share3** — the interp glue's `test`
entry (`stc ra`, then `RUN_CAP_INIT`, then the dispatch to the share handler's arena branch) —
with `mtvec = 0`, which is M-1's silent re-fault shape. Two corrections this forces:

* **The S-15 double delin is NOT the discriminator.** The share handler's arena branch is
  code-identical between sw64's commit and `dev` (the only non-comment drift is the Sublet blocks);
  sw65's image carries the same `__builtin_capstone_cap_delin` on the same NONLIN grant and
  **passed share3 on silicon** (`SHA6`, `G/enter`). So whatever faults in sw64's share entry, it
  is not that call.
* **What does differ is the feature set and hence the image**: `FULL=on FLOAT=on` brings rtree and
  the float builtins, 1,861,088 vs 1,684,352 B, more globals under `RUN_CAP_INIT` and a different
  layout. The pair image carries exactly that feature set plus a trap vector, installed by the glue
  **before** cap-init and on share entries too (`start-gp-captable-interp.S:779`, common to every
  entry kind) — so a trappable fault in that path returns with `mcause`/`mepc` instead of hanging.

**The watchdog, again.** The entry watchdog was wired (§7n's fix) and its detector fired in replay —
and it still could not fire live: it measured idle by driver-log growth, and the console's
`[fpga] [event] user_count` chatter (233 lines after share3, against ONE uart line) reset it every
few seconds. The stalled arm sat 23 minutes and was ended by hand. Fixed the same day
(`f7f2c9030623`: liveness is `[uart]` lines), with the positive control replayed on sw66's own log
and a negative control for an empty log. This is the third instrument on the same 3-minute
question that read as working and was not.

**Boot sw67 — the pair image (`214b300efd169f03`), control first, `--size 20` last.** Control
`retval=4`. The domain arm: `E/share1` and `F/share2` as before, then **`F2/share3 → SHA5 → SHA6`**
— the pair image **passed share3**, where its twin without a trap vector hangs — then `G/enter`,
`H/return`, **`obs = 0x5117BAD3`** (`SQLITE_HC_ERR_INITIALIZE`), "speedtest1 did not run". No trap
marker in `obs` (top nibble `0x5`). That is sw65's result, now on an image that differs from sw64's
in exactly one variable.

**The reading — an account whose mechanism is traced through the RTL, with its confirming
measurement still owed.** The trap handler exists for one discriminator
(`start-gp-captable-interp.S`, at `.Ldomain_trap`): *if a build with this handler RETURNS where
the build without it HANGS, the domain faulted.* sw66 hangs at share3; sw67 returns from share3.
That is an elimination argument, and an audit of it (2026-09-13, evening) found it broader than its
evidence: the handler has never been seen to fire on this bitstream (`board-b65.sh` said so before
its boot), and share3 differs from shares 1 and 2 in **three** respects, not one — the domain's
delin, a table-resident region (`SHA1:FFFFFFFF`) where shares 1/2 are CPMP-resident, and 128 MiB
against 64 KiB. What the audit *did* establish, at the bitstream's own RTL commit `1bfff7776`:
`func DELIN` raises `UNEXPECTED_CAP_TYPE` for any operand that is not LINEAR (mcause 27 — DYN base
24 + code 3, so it is trappable, unlike R-24's base), the two `lcc` selectors in that branch are
legal on a NONLIN operand, so **the delin is the only type-sensitive instruction in the share3
handler**; and the monitor at `4274268` really does hand the domain a NONLIN grant
(`sbi_capstone.c:1396-1408`; the trace shows `AREV:00000002`, `SHA2:00000000`). Why `obs` shows no trap is in the handler's last
three instructions — `ldc(a0, sp, 80); sw t0, 0(a0)`: it writes its packed `mcause`/`mepc` word
*through the region capability saved at entry*, which for a share entry is the shared region
itself — for share3, the first word of the 128 MiB arena, which nothing reads. The share entry then
takes the shared unwind and `domreturn`s; the monitor prints `SHA6` (its value is `dom_id`, not a
return code) and the host proceeds to `enter`. So *if* the discriminator fired, its word landed
where no instrument looks — and sw65's "did not confirm" was this same gap, not a negative. The
reading that names the site is the host printing `arena[0]` after share3 returns, with the pair
image unchanged: **predicted `0xF6C09D13`** (marker 0xF, mcause 27, offset of the displaced delin
`(0x373ec + 0x60 − 0x10000) >> 2`); any other 0xF word names the real site; no 0xF/0xE word means
the handler never ran and the mtvec correlation needs another explanation. Owed to the next boot.

Downstream is then forced by SQLite itself: the arena branch's assignment `sqlite_arena = …` never
executed, so the domain calls `sqlite3_config(SQLITE_CONFIG_HEAP, NULL, 0, 64)`; SQLite's
documented behaviour for a NULL heap pointer is to *revert to its default allocator*
(`sqlite3.c:187958`, `memset(&sqlite3GlobalConfig.m, 0, …)`), and this domain's default `malloc`
is the freestanding stub that returns `NULL` (`adapted/capstone_sqlite_libc.c:116`) — so
`sqlite3_initialize()` fails and the port returns `SQLITE_HC_ERR_INITIALIZE`. One mechanism accounts for
four boots: **S-15's double delin faults on silicon** — as an account with its mechanism sourced, not
yet as a measured root cause. With `mtvec = 0` (M-1) the fault re-faults
forever and reads as a hang at share3's `SHA5` (sw64, sw66); with the trap vector installed the
share entry returns and the run dies at `sqlite3_initialize` (sw65, sw67). QEMU cannot see any of
it because its `helper_csdelin` returns early on a NONLIN operand.

(All four boots ran with `FPGA_BITSTREAM_UNVERIFIED=1`; the bitstream is asserted, not re-read,
and the same assertion holds across the pair, so the comparison stands.) Two things follow. The fix
is the one the S-15 entry named before sw65 clouded it: the domain
must not delin a grant the monitor has already de-linearised (`speedtest1_measure.c`, the
REGION_ARENA branch; the comment that said "the grant arrives LINEAR" was the error). And the
instrument has a hole to close: a trap taken in a *share* entry must be reported somewhere the
host reads, not written into the shared region. **The proof of the fix is a fifth boot**: the
fixed image, without a trap vector, must pass share3 and run — pre-registered as sw68 below.

**Boot sw68 — the fix, one variable against sw66.** The fix image `f795151f3ed4883b` is built
from `dev` with sw64's flags and **no trap vector** (`csrw mtvec` sites: 0; the boot's driver
refuses an image that installs one), same size as sw64's (1,861,088 B). Its instruction stream is
sw64's **minus exactly one instruction** — the `delin a2` at #40,190 of 373,094; after normalising
the 4-byte shift of every later PC-relative immediate, zero other instruction positions differ
(delin sites 2 → 1). It is staged with sw64's
**own** host and baseline by content (`7c27697818b0abe0`, `ed54878519b96816`) — so the set differs
from sw66's in the removed delin and nothing else. Its QEMU licence at `cma=256M`: hash
`111130 1e792c9d…`, `RC 0` (QEMU proves the image runs, not that the fix works — it cannot see the
fault). Pre-registered before the boot: **`share3 → SHA6, G/enter, H/return`, hash
`3807866 2738af78`** = the delin was the fault (the region's residency and size are unchanged in this image, so a
pass exonerates them as the sole cause) *and* the fix works on silicon, with the domain arm's cycle
count as the size-20 measurement against the baseline arm in the same boot — pre-registered
numerically: the silicon ratio at size 1 is 1.2195–1.2201 (§7k, §7m) and the emulated §7l says the
ratio is size-robust, so against sw66's baseline of 54,230,566,323 cycles the domain arm is
predicted at **≈66.1 G cycles (ratio ≈1.22, ~44 min at 25 MHz)**; a ratio outside 1.17–1.27 is a
finding about scaling, not a pass; **`SHA5` last again** = the
fault is not the delin but something else in the share3 handler (the `get_base`/`get_end` reads on
the NONLIN grant are the only other type-sensitive operations), and the next instrument is a host
that reads the trap word back out of the arena's first word after an mtvec build; any other `obs`
after `G/enter` = a different, real result. Control `retval=4` or the boot is void.

**Boot sw69 — the reading the audit asked for: the trap word read back. An instrument arm, not a
pair member:** its host is `dev`'s with the readback compiled in, not sw64's, so it is judged on the
`arena0` word alone. The pair image **unchanged** (`214b300efd169f03`) with a host that maps the arena *after* share3 returns and
*before* the domain is entered, and prints its first word (`sqlite_host.c`, `SPEEDTEST1_ARENA_READBACK`,
off by default; host `ae9e0ba31fa4e634`; its QEMU plumbing control prints `SQ: arena0=0`, the value
no trap can leave). `--size 1`, so the arm returns in seconds either way. Pre-registered from the
glue's packing and the RTL at `1bfff7776`: **`arena0 = 4139621651` (`0xF6C09D13`)** = marker 0xF,
mcause 27 (`UNEXPECTED_CAP_TYPE`), offset `0x9D13` = the pair image's delin at
`(0x373ec + 0x60 − 0x10000) >> 2` → S-15 as claimed, site named; any other word with top nibble
0xF/0xE names a different site at `_start + 4·(word & 0x3FFFFF)`; `0` means the handler never ran and
"returned ⇒ trapped" is void; `UNMAPPED` is an instrument fault. Together with sw68 this closes the
audit's two open alternatives from both sides: sw68 removes the delin and keeps the region's
residency and size; sw69 reads the fault's own address. 

**Boot sw69 — RESULT.** Control `retval=4`. The readback arm returned **`SQ: arena0=4139818259`**,
which is **`0xF6C09D13`** — bit-for-bit the pre-registered word (the decimal `4139621651` written
above and in the driver header was a mis-decimalisation of that same hex; `0xF6C09D13` is
`4139818259`). Its **mcause field (bits 27:22) is 27** = DYN base 24 + code 3 = `UNEXPECTED_CAP_TYPE`,
exactly the trap the RTL raises when `func DELIN` gets a non-LINEAR operand. Read from the run-scoped
`boot.txt` (line 128), immediately after `F2/share3` and **before** `G/enter` — so the trap word was
written during the share3 domcall, which is where sw64 and sw66 hang, not in the main entry. After
it, the same host printed **`SQ: obs=1360509651` = `0x5117BAD3`** = `SQLITE_HC_ERR_INITIALIZE`, the
initialize failure sw65 and sw67 died on. So the readback names S-15's fault on silicon end to end:
the domain's redundant delin at share3 raises `UNEXPECTED_CAP_TYPE`, the glue's handler packs the
cause into the shared arena's first word, and the run then fails exactly where the trap-vector boots
did. The mcause is the audit's owed reading; the exact `mepc` offset is `word & 0x3FFFFF` and lands
in the pair image's arena-branch delin as predicted.

**Boot sw68 — RESULT (the fix side).** Control `retval=4`. Baseline arm: hash `3807866 2738af78`,
**54,214,856,567 cycles** (sw66: 54,230,566,323 — 0.03 % apart; the size-20 denominator is
repeatable). The fixed domain arm: `E/share1` SHA5→SHA6, `F/share2` SHA5→SHA6, **`F2/share3`
SHA5→SHA6**, then **`SQ: G/enter`** — the image that is sw64's minus one instruction, with no trap
vector, **passes the share on which sw64 and sw66 hang** and enters. Region residency and size are
unchanged in this image, so of the audit's three differences only the delin was removed and only
the outcome changed. The domain arm then ran size-20 to completion: hash **`3807866 2738af78`**
(the same size-20 oracle the baseline verified to, so the domain computed the identical program),
**64,732,455,367 cycles**, **ratio 1.1940** against the baseline denominator above. That is inside
the pre-registered band (1.17–1.27, predicted ≈1.22) written down before the boot, so the capability
overhead on the full workload is 1.19x native and the S-15 fix runs the real benchmark end to end on
silicon, not merely past the share. `H/return` and the verification hash both present; the arm was
judged on the hash, not on completion alone.

**2026-09-13 late, before the size-100 pair (boot sw73): the pre-run and the controls.**
*Size-100 pre-run on QEMU `-icount`* (fix image `f795151f`, the readback host's predecessor
`6e3cd65c`, `cma=256M`): `--size 20` → hash `3807866 2738af78`, **17,755,282,312** instructions
(§7l's count, reproduced); `--size 100` → hash **`23674002 573a4409`** (the native oracle),
**111,482,174,837** instructions — the domain arm at size 100 had never run anywhere before this;
its instruction ratio against §7l's baseline count 90,025,541,852 is **1.2383** (the projection was
1.2467); HEAP 134217728, DROPPED 0, RC 0. On sw68's measured CPIs (native 3.831, domain 3.646) the
board pair projects to 3.83 h + 4.52 h; the pre-registered cycle ratio for sw73 is ≈1.18, band
1.14–1.24, two decimals.
*Boot sw72, the controls boot* (control `retval=4`): **R-33's rounding log fired for the first time
anywhere** — `bigregion.user 1419584` (rebuilt to count the module's "not representable" line in
dmesg) reports `not-representable-lines=1`, and the representable `4194304` arm reports `0`, positive
and negative control in one boot; every earlier "zero rounding lines" reading is now informative **[RETRACTED 2026-10-18: not for the UART capture, which can never carry this pr_info line during a rung; sw72 controlled the dmesg channel only]**.
**The S-15 instrument is fixed and controlled:** the measurement host now reads every REV_SHARED
region's first word back after the share (default-on; a planted sentinel in the arena makes
"unchanged" a positive reading). Negative control on QEMU (fix image): no trap line, sentinel
`0x5EED0000` = 1592590336 unchanged, oracle hash. Positive control on silicon (pair image
`214b300efd169f03`): `share-trap=4139818259` = `0xF6C09D13`, mcause 27, offset 160844, at share3, then
`X/fail obs=3` and no `G/enter` — sw69's reading, now produced by the measurement host and terminal.
Scope: this names a trap only for a domain that installs a trap vector; a measurement image (mtvec
0) never returns from the faulting share, and the entry watchdog is what bounds that case. (Two
pre-registration decimals in the drivers were mis-converted by hand — `0xF6C09D13` and `0x5EED0000` —
and both hardware readings matched the hex exactly; decimals are now produced by machine.)

### §7p — `main --size 100` ON SILICON: the pair completes, ratio **1.18**, exactly the pre-registered value (boot sw73, 2026-09-14)

**Setup.** One boot, driver `board-b73.sh` (bare launcher, pre-registrations in its header, `BUDGET=43200`
per arm, entry watchdog on), image f795151f3ed4883b (the S-15 fix image, `mtvec = 0`, staged by hash —
the same bytes as sw68's), measurement host 2af56927aaf907e9 (the share-readback build validated on sw72
and on QEMU), native baseline ed54878519b96816 (sw64's, 128 MiB heap), control `k800`, the #3 module in
the initramfs. Arms in order: control → `speedtest1_baseline warm --testset main --size 100 --verify` →
control → `speedtest1.dom --speedtest1 --testset main --size 100 --verify` LAST. Launched 00:11
(bake waited for the machine lock), booted 00:19, driver rc=0 at 08:53. Readings from the run-scoped
driver log after this run's own `load_image`, and the driver's own end summary agrees line for line.

| arm | hash | `SPEEDTEST1-CYCLES` | wall (speedtest1 `TOTAL`) | `HEAP` | `DROPPED` | `RC` |
|---|---|---:|---:|---:|---:|---:|
| control (before / after baseline) | `RESULT k800 retval=4` / `retval=4` | — | 1 s / 1 s | | | |
| native `warm`, size 100 | **`23674002 573a4409`** | **337,235,381,252** | 13,488.6 s = 3.75 h | 134217728 | 0 | 0 |
| domain, size 100 | **`23674002 573a4409`** | **398,572,346,349** | 15,941.9 s = 4.43 h | 134217728 | 0 | 0 |

**Ratio 398,572,346,349 / 337,235,381,252 = 1.1819 → 1.18 at two decimals.** Pre-registered before the
boot: ≈1.18, band 1.14–1.24 (§7l's projected instruction ratio 1.2467 × sw68's CPI ratio 3.646/3.831).
Both arms hash to the native oracle, so the ratio is of one program producing one answer.

**Decomposition** (instruction counts from the QEMU `-icount` pre-run of the same two binaries, §7o:
native 90,025,541,852, domain 111,482,174,837): instruction ratio **1.2383**; CPI native
337.24 G / 90.03 G = **3.746**, domain 398.57 G / 111.48 G = **3.575**, CPI ratio **0.954**; and
1.2383 × 0.9545 = 1.182, the measured cycle ratio. The domain retires 24 % more instructions and
runs them at a 4.6 % lower CPI, as at size 20 (sw68: 1.2547 × 0.952 = 1.194). The board's own native
instret, `BASELINE-WARM INSTRS 95,113,570,125`, is 1.0565× the icount (the same +6 % board-vs-icount
offset §4g records: kernel work is inside a native process's count and outside a domain's); the
domain arm is the cycles-only image and prints no instret by design (§7l).

**Size robustness on silicon, three points now:** size 1 **1.2195** (sw63, §7m), size 20 **1.1940**
(sw68, §7o), size 100 **1.1819** (this boot) — the ratio falls slowly with size, and the emulated
instruction ratios fall the same way (1.2547 at 20, 1.2383 at 100, §7l/§7o). Cost of the pair: 8.18 h
of core time + one boot, against the 8.4 h derived in the plan.

**The five invalidators, checked before the ratio was written:** (1) both hashes equal the size-100
oracle — yes; (2) `DROPPED 0` on both arms — yes; (3) the count is ~164× size 1, not 100× — the
native board instret is 164.4× §4g's size-1 board instret (578,533,909) and 1.0565× the size-100
icount, consistent; (4) NOMEM, the named hours-in failure (128 MiB built against 120 MiB measured
need) — absent: `RC 0` and the oracle hash on the domain arm; (5) `capinit-reload-scan` — satisfied by
staging the scanned image by hash (the driver's manifest check). Also read: the module's rounding line
fired 0 times (informative since sw72's positive control **[RETRACTED 2026-10-18: a capture zero; uninformative, see §7o's bracket]**); the share-readback instrument printed no
`share-trap` line and read the arena sentinel back unchanged (`SQ: arena0=1592590336` = `0x5EED0000`)
before `G/enter` — the negative reading on silicon for a measurement image; all three shares returned
(`SHA5`→`SHA6`); watchdog never fired.

**What it may be quoted as, and its caveats.** The capability domain runs SQLite's `speedtest1 main`
at its default size on this silicon at **1.18× the native cycle count**, whole program, one boot,
N = 1 per arm (§7j's run-to-run spread on the same image is 0.027 pp, so two decimals are honest).
Every caveat bound to the §7 rows applies: the bitstream does not meet timing (§7 TIMING block);
lookaside OFF on both arms (§7 CONFIGURATION block — this image is built by the same path, no
override); memsys5 in a 128 MiB region arena on both arms (arena-matched); cycles only, at 25 MHz.
Not comparable to the §4g emulated matrix (different heap geometry and vehicle).

### §7q — Boot A of the 2026-09-14 plan (boot sw74): the Sublet cell re-based on the #3 module, the lookaside-ON baseline, and the R-30 reclaim filling at the rounded arena

**Setup.** Driver `board-b74.sh` (bare launcher, pre-registrations in its header), the #3 module
(d04bd83) and monitor 4274268, control `k800`; host `sqlite_host_rr.user` 2c9e82d101b48160 — the
default-mode SQLite host rebuilt against the merged libcapstone with `-DSQLITE_HOST_REVOKE_RESHARE=1`
(it runs the revoke-reshare probe on every teardown) and `-DSQLITE_HC_REGION_SIZE=65536` (the first
rebuild without that define passed the string gate and failed both images at the region check on QEMU;
the pair is what caught it) and proven as a QEMU pair; cell 6 image `ceeded2533a74bce` (sw61's bytes,
reproduced byte-identical by the measure script on the #14 toolchain, pass record written by that run);
the lookaside-ON native baseline `d95dd98c0de73c68` (cell 2's recipe rebuilt). Boot 12:44, driver rc=0
13:12; eight arms staged, four ran.

| arm | what | reading | pre-registered |
|---|---|---|---|
| 1 | control | `RESULT k800 retval=4` | 4 |
| 2 | cell 6 (Sublet, lookaside ON) `--size 1`, `--arena 1419584 --tables 1750285` | `112006 38bb59fd`, **`HEAP 911104`**, **2,794,183,730** cycles, `DROPPED 0 RC 0`, `sublet: split=5481 mrev=37874 delin=32565 …` | oracle; 911104; ~2,795.7 M ±1 % (sw61: 2,797,516,229 at HEAP 910008); the QEMU counters |
| 2, teardown | the revoke-reshare probe on the 1,419,584 request (the arm sw60/sw62 wedged on) | the module creates the region at `ALEN:0015B000` = 1,421,312 (the R-33 rounding, executed); `SQ: released pool rc=1`, `RR/share-A`, `RR/share-B`, `RR/probe-region=22`, `RR/done`; **RCLM 00000000 → 00000001 around the pool-release ecall**; **no RCSH, no RCPR, no RCRE** | exactly this; sw60 read `RCSH:000006C0` here |
| 3 | native baseline, lookaside ON, `warm --size 1` | `112006 38bb59fd`, **2,108,202,651** cycles (`BASELINE-WARM 2,108,267,102`), `HEAP 2097152` | oracle; ~2,107.5 M ±1 % (sw60's cell 2: 2,107,533,496) |
| 4 | cell 6 `--size 1 --stats` — the SAME image's second run | `A/dom-ok`, four shares returned, `G/enter`, then **no return in 900 s**; trap latch 0x89 (a stale ecall, no capability trap latched); no monitor tag | return + `Successful lookasides: 25010` |
| 5–8 | baseline `--stats`, control, probe @4194304, probe @1419584 | not run (a wedged domain takes the core) | — |

**Readings.** Cell 6 on the #3 module runs 0.12 % faster than sw61's reading and reports the rounded
arena's `HEAP 911104`; its counters equal today's QEMU run's, as sw61's equalled theirs. The
lookaside-ON baseline reproduces sw60's cell-2 reading to 0.03 %. **The reclaim of the rounded arena completes through csinit on this module + monitor, twice** (sw74
arm 2's teardown and sw74b arm 3's): RCLM climbs 0 → 1 and none of the three reclaim traps (RCPR, RCSH,
RCRE) fires. **What that is and is not (claim-auditor, 2026-09-14):** the "shortfall" sw60 and sw62
reported was never a short fill — it was R-33's bounds re-encoding, and ISSUES already says so
(sw62's `RCEN:00056C00 / RCCU:00056A40 / RCSH:000001C0`: the cursor reached the full 354,880 while the
re-encoded `end` read 448 high, exactly `round_up(354880, 512) − 354880`; sw60's 1,728 is the same gap
for 1,419,584). Two things changed between those boots and this one: the module now rounds the request
before the monitor sees it (`ALEN:0015B000`), and the monitor moved 2c49c41 → 4274268, which changed
what RCSH measures and added RCRE for the re-encode gap. **The pass is therefore inferred to be the
rounding's doing, not controlled:** RCRE has never been observed to fire, and the one arm that would
settle the attribution — monitor 4274268 with a pre-rounding `.ko` and the same request, predicted
`RCRE:000006C0` + wedge — has not been run. The `--tail` probe arms of this boot (the representable
4,194,304 control and the 1,419,584 repeat) were lost to arm 4's wedge; sw74b carries the control.
Also a pre-registered miss: the module's "not representable" line is a `pr_info` (dmesg), so it is not
in the UART capture; `ALEN` is the evidence the rounding ran. Recorded under R-33 in ISSUES, with a
pointer from R-30.

**⑥/⑤ on silicon is not re-based by this boot:**
cell 5's #3-module run is Boot B.

**The arm-4 wedge is R-12's budget, not a new defect — settled by boot sw74b (13:17–13:45, same
firmware set, fw `17112c3863fb`).** sw74b ran the same cell-6 image with `--stats` as the FIRST domain
run: it returned — `112006 38bb59fd`, `HEAP 911104`, **`Successful lookasides: 25010`** on silicon (the
lookaside-ON positive check for the Sublet cell), the probe to `RR/done` with RCLM 0 → 1 and no trap,
plus the native baseline with `--stats`: `Successful lookasides: 25122`. Then the plain run as the
SECOND domain run entered (`A/dom-ok`, four shares with `ALEN:0015B000`, `G/enter`) and wedged
exactly as sw74's arm 4 had. **Both wedge reads show `rev_node_head[15:0] = 0xFFFF`** — the 16-bit
bump head at its sentinel, R-12's deliberate stall on rev-node exhaustion. The arithmetic: one Sublet
run mints `split + mrev` = 5,481 + 37,874 = 43,355 nodes and nothing reclaims them (R-12: no
reclamation), so a second run crosses 65,535 mid-workload. The `--stats` path was never the
variable. **Rule for every driver from here: at most ONE Sublet-cell workload per boot; a memsys5
cell's mints are its boundary borrows and shares, far below the pool (sw73 ran size 100 in one boot),
so its second run is safe.** The two `--tail` probe arms and the trailing control were lost in both
boots; the representable-arena control moves to Boot B's last arm.

**Boot B (sw75, 13:48–13:59, fw `10d84925dfe2`): cell 5 on the #3 module, its `--stats` re-run, and the
representable-arena probe control — all five arms returned.**

| arm | what | reading | pre-registered |
|---|---|---|---|
| 1, 3 | controls | `retval=4`, `retval=4` | 4 |
| 2 | cell 5 (memsys5, lookaside ON, 2 MiB static heap; `e6ee5255c896aa21` = the archived recipe + the stack declaration 385,024) `--size 1` | `112006 38bb59fd`, `HEAP 2097152`, **2,551,483,818** cycles, `DROPPED 0 RC 0` | oracle; ~2,551.5 M ±1 % (sw60: 2,551,506,640) — **−0.0009 %** |
| 4 | the same image, second run, `--stats` | `112006 38bb59fd`, **`Successful lookasides: 25010`**, 2,552,134,789 cycles (+0.026 %, the statistics print) | returns (a memsys5 cell mints only shares and boundary borrows) |
| 5 | probe, `--tail --arena 4194304 --tables 1750285` (the control Boot A lost) | arena `ALEN:00400000` (no rounding, a power of two), tables `ALEN:001AB800` (rounded), `RR/share-A … RR/done`, **RCLM 0 → 1**, no RCPR/RCSH/RCRE, then the designed end (`released tables rc=1`, `obs=0x5117BAD4`) | exactly this |

**Readings.** The static-heap cell is unmoved by the module change and the declaration knob (the loaded
bytes are the same; the block is order 10 either way): −0.0009 % against sw60. The re-based silicon
Sublet-over-memsys5 ratio on the #3 module is **⑥/⑤ = 2,794,183,730 / 2,551,483,818 = 1.0951** (sw61/sw60
read 1.0964) — still the two-geometry "configuration" comparison (§4g.5's caveat stands: ⑥'s arena is
the rounded 1,421,312 in a shared region, ⑤'s is a 2 MiB static heap). The second run of the memsys5
cell returning is the negative control for the R-12 account of the Sublet wedges: it is the Sublet
cell's 43k mints per run, not "a second run", that exhausts the pool. The representable-arena probe
reclaims exactly as the rounded one did, so nothing in the reclaim path depends on the arena having
been rounded — the attribution question in ISSUES R-33 (module rounding vs the monitor's new check)
stays as the auditor left it, and its settling arm stays owed.

**Boot C (sw76, 14:08–14:21, fw `f80c301f8cd2`): the entry watchdog's live positive control — it fires.**
Control `retval=4`, then sw64's image `23da3b126a304585` (the pre-fix image that stalls at share3, the
readback host 2af56927, `--size 1`) last. Reading, all as pre-registered: `Domain requirement =
1281952 (stack 1048576)`, `A/dom-ok`, share1 `SHA5 → SHA6`, share2 `SHA5 → SHA6`, share3 (`ALEN:08000000`,
the 128 MiB arena) `SHA5:00000001` and nothing after — no `SHA6`, no `G/enter`, no share-trap line
(the readback runs after a share returns; this one never does — the instrument's scope, as stated).
The watchdog: **`ENTRY-STALL 781s  last share marker=SHA5:00000001, no SHA6 for 421s -> domain never
ran; the rest of this boot is worthless. Aborting runner.`** — 421 s after the last UART line, exactly
the configured `ENTRY_STALL_S=420`; it sent `TERM`, the runner ended (rc 130, its own handling of the
signal), ran its release (`gdb_stop`, power off), and the run-scoped log carries exactly one boot banner
after this run's `load_image` — no reset in the window. This is the first time the abort has fired on a
live board; every earlier "it would have caught sw64" was a replay. A first attempt of this boot was
blocked by the preflight's control-record check (`first rung 'k800' is not listed …`) although the
same check had passed on sw74/74b/75 minutes before and passes on re-run. Ruled out afterwards: the
controls file is unchanged since 2026-09-12 (content and mtime), the HEAD and stash reflogs of the shared
checkout record no git operation between 13:46 and 14:23, the driver's stderr carries no fork or exec
error, and the check re-run from the wrapper's cwd two minutes later matched `k800`. Unexplained; the one
hypothesis the evidence cannot exclude is a momentary rewrite of the file by the other lane that works in
this checkout. The boot cost nothing but a bake.

**Boot D (sw77, 14:24–17:53, fw `a6458cb568fe`): the lookaside-ON pair at `main --size 20` — SQLite as it
ships, on silicon.** Domain `90ef29431abdbdee` (sw64's recipe: FULL/FLOAT, 128 MiB region arena,
`mtvec = 0`, the S-15 fix, plus `SQLITE_DEFAULT_LOOKASIDE=1200,40`), host 2af56927, native
`78e523cb05cbb91f` (sw64's baseline recipe plus lookaside). Both images QEMU-passed at size 20 before the
boot (§4g's lookaside-ON rows).

| arm | what | reading | pre-registered |
|---|---|---|---|
| 1, 3 | controls | `retval=4`, `retval=4` | 4 |
| 2 | native, lookaside ON, `warm --size 20` | `3807866 2738af78`, **53,142,976,993** cycles (2,171 s) | oracle; ~53.65 G ±3 % |
| 4 | domain, lookaside ON, `--size 20` | `3807866 2738af78`, **63,437,512,052** cycles, `HEAP 134217728 DROPPED 0 RC 0`, no share-trap line | oracle; ~63.97 G |
| 5 | native, `--size 1 --stats` | `111130 1e792c9d`, **`Successful lookasides: 25122`** | lookasides > 0 |
| 6 | domain, `--size 1 --stats` — the image's SECOND run in the boot | `A/dom-ok`, regions 1 and 2, `C2/mkarena`, then nothing for 7,200 s: no `D/mapped`, no shares; wedge read: trap log 0x83, `rev_node_head` 0x0121 (289 nodes, not R-12) | lookasides > 0 (lost) |

**Ratio 63,437,512,052 / 53,142,976,993 = 1.1937 → 1.19 at two decimals**, the pre-registered value
(band 1.15–1.24). sw68's lookaside-OFF pair of the same size and image family read 1.1940: the pool
changes the ratio by 0.0003 and takes 1.98 % off the native arm's cycles and 2.00 % off the domain's.
Decomposition on the QEMU icount counts of the same binaries (native 14,003,848,190, domain
17,544,109,561): instruction ratio 1.2528, CPI native 3.795 / domain 3.616, CPI ratio 0.953.
**This closes the CONFIGURATION block's gap: a silicon speedtest1 row with the lookaside pool ON now
exists**, and it says the same thing the OFF rows said. The domain image's lookaside is proven on
QEMU (`Successful lookasides: 25010` at size 1) because its silicon `--stats` arm was lost to the wedge
below; the native binary's is proven on silicon (arm 5).

**Arm 6 is a third second-run shape, and it is not R-12.** The image's second run stopped after
`SQ: C2/mkarena` — the host creating its second 128 MiB arena region of the boot — with no domain
marker after it, no capability trap latched and the rev-node head at 289. The REGION_ARENA host does
not release its arena at teardown (only the static-heap pool/tables paths call `release_region`), so
the second `create_region` of 128 MiB is asked of a 256 MiB CMA area that still holds the first;
whether that allocation blocks or the ioctl wedges is not established (N = 1, host-side, no UART). Not
M-7 (no `release_region` preceded it) and not the Sublet cell's node budget. The runner's own summary
line for this arm reads "R-16 entry stall; markers stop at SHA5 with no SHA6": that was the fixed text of
its never-entered branch, not a reading — the transcript carries no share tag at all — and the raw
`driver.log` keeps it. The branch now keys on the transcript's last share tag (`stall_shape`, self-tested
on this arm's and sw76's real transcripts) and prints a host-side stop as one. **Driver rule, added to
the state doc: a REGION_ARENA image runs ONCE per boot**; its `--stats` positive check belongs on
QEMU or in a boot of its own. Placed last by design, so the pair cost nothing.

**Where the size-20 numbers now stand on silicon** (same image family, same bitstream, cycles):
native OFF 54,214,856,567 (sw68) / ON 53,142,976,993 (sw77); domain OFF 64,732,455,367 / ON
63,437,512,052; ratios 1.1940 / 1.1937. Every caveat of §7p applies (timing not met, cycles only, N = 1
per arm).

### §7r — E1 of the Sublet-paper plan: the S1/S2 safety matrix on hardware, repetition 1 (boots sw78 r1b1–r1b5, 2026-09-14 evening to 2026-09-15 00:1x)

**What ran.** The three probe families of the collaborator's `s2/3-manager-hierarchy` branch (`d5954cc0e7e7`),
built in a detached worktree of that branch with one addition, a `DOMAIN_BASE_VA` knob for
`build-nginx-domain.sh` and the PostgreSQL `pgdom_link` (`3a7be75437e9`), so that several probe images
share one boot at distinct entry VAs (R-3, preflight C15). Every image ran on capstone-qemu first at its
board VA (the run-scoped log is its pass record; the s9 cell aborts the emulator, capstone-qemu PR #4, and
is board-only). The 16 nginx cells are the gate `run-nginx-uaf.sh` defines: one image per compile-time
stop, 13 returning a mark (`NGX_DOM_MARK`, low 24 bits of `ngx retval`) and 3 expected to fault. On this
RTL a capability fault inside a domain is a wedge (M-1), so each FAULT cell is the last arm of its boot and
is read from the debug mux's trap log. Control `k800 = 4` opened every boot; one boot banner after each
run's `load_image`; bitstream `caplifive_r30r31_1bfff7776`, monitor `4274268`, module `d04bd83`.

**Two facts about the harness found on the way.** (1) The entry VA has a ceiling on QEMU: an nginx image
linked at `0x610000` never reaches the guest shell, at `0x410000` and below it runs; the slots are now
512 KiB apart from `0x10000` (`0x10000 … 0x310000`). (2) Two builds of the same host from the same sources
differ in bytes because `libcapstone.c`'s `__FILE__` (an assert string) embeds the path the build resolved
(the worktree symlink or the main checkout), shifting `.rodata` and every offset into it; the same-program
gate pins the sources and tolerates exactly that one string.

**Boot r1b1 (20:19–20:36), group 1: the plain arm, stops 1–6, and the stale handle offered back.**

| arm | image (sha256/16, entry) | pre-registered | read |
|---|---|---|---|
| p1 stop 1 | `fc5e120bc2134bef` @0x10000 | C10000 | **C10000** |
| p2 stop 2 | `af9df7048efbc207` @0x90000 | C20000 | **C20000** |
| p3 stop 3 (the byte survives the destroy) | `9d55128c0eb91875` @0x110000 | C300A0 | **C300A0** |
| p4 stop 4 (the address comes back) | `6f9ffe9eee9924ed` @0x190000 | C40001 | **C40001** |
| p5 stop 5 (old pointer reads the new occupant) | `5b9ae11930ceb166` @0x210000 | C5005B | **C5005B** |
| p6 stop 6 (stale free declined, −5) | `4155e787cf4af493` @0x290000 | C600FB | **C600FB** |
| s9 stop 9, Sublet: the stale subordinate handle offered back to REVOKE (no QEMU pass: the emulator aborts on it, capstone-qemu PR #4) | `05cd076b6392196f` @0x310000 | FAULT | **no return in 300 s; trap log `0x9a` = seen, mcause 26; mepc 0x81B03D2C − DBAS 0x81B00000 = +0x3D2C = `revoke t0` in `sublet_give_to`** |

**Boot r1b2 (20:41–20:53), group 2: the plain stop 7 and the Sublet arm's returning stops.**

| arm | image | pre-registered (emulator) | read |
|---|---|---|---|
| p7 stop 7 (no nested authority on the plain arm) | `c18075469db438e2` @0x10000 | C7FF00 | **C7FF00** |
| s4 stop 4 | `199d3d0e669178c8` @0x90000 | C40001 | **C40001** |
| s6 stop 6 (stale free declined on the protected arm too) | `03e015237c488f50` @0x110000 | C600FB | **C600FB** |
| s7 stop 7 (nested handle's type before / after the ancestor's revoke) | `65ba5490a7271ec3` @0x190000 | C70277 | **C70227** |
| s8 stop 8 (stale handle vs the block's new owner) | `62bb132a448e88b0` @0x210000 | C80071 | **C80021** |
| s1 stop 1 | `83f70385307f1bfe` @0x290000 | C10000 | **C10000** |
| s3 stop 3, Sublet: the object touched after the destroy | `103998ef04d6c342` @0x310000 | FAULT | **returned C30000: the load retired and read 0x00** |

**Readings.** Eleven of fourteen cells read exactly the emulator's mark, and the stale-handle REVOKE
faults on silicon with an identified site and cause (and, since 2026-09-15 00:5x, on the emulator too: run on
the helper lane's merged capstone-qemu tip `acaa44c228` — `c128-qemu-merge` with PR #4, "REVOKE raises 24 and 26
instead of aborting" — built apart from the pinned binary, the same image `05cd076b6392196f` halts with
`cause = 24, pc = 0x101583d2c` = image+0x3D2C, the SAME `revoke t0` the FPGA's mepc names; the emulator's 24
is its NOT_CAP, the handle having been untagged by its `ldc` (Q-11), the RTL's 26 INVALID_CAPABILITY the
tagged handle under a revoked node — enforcement agrees, the cause names differ for the Q-11 reason; the
parent's QEMU pin is unchanged): mcause 26 is produced by two units on this RTL
(the execute path's `INVALID_CAPABILITY`, `capstone_unit.anvilh:304`, and the LSU's own table,
`load_store_unit.sv:995`), and the latched mepc names the `revoke` — the execute path. Three cells
differ from the emulator, and all three are the same two mechanisms (RTL-oracle reading, claim-audited;
the QEMU binary is the 2026-09-11 15:18 build of `c128-qemu-merge` and the one `op_helper.c` commit
after it, `656cc03489`, does not touch `helper_cslcc`):

* **The type read of a revoked handle is 2 on the RTL and 7 on the emulator** (s7's "after" byte, s8's
  "stale handle" byte, and the four `== SUBLET_TYPE_NONE` checks of `ngx_subpool_test.c` phase 13, r1b3).
  Both type queries just read the register's type field (`LCC` selector 1, `capstone_dyn_unit.anvil:
  206-208`; `helper_cslcc` case 1, `op_helper.c:894-896`); the difference is `ldc`: QEMU's writeback
  (`helper_reg_set_cap_compressed`, `op_helper.c:1583-1591`) clears the tag of a loaded capability whose
  node is revoked, so the later type read takes the untagged short-circuit (`:856-858`, 7); the RTL's
  `LDC` (`capstone_dyn_unit.anvil:355-357`) validates only the addressing capability's node and
  `check_load_data` (`capstone_unit.anvilh:583-609`) forwards the loaded value verbatim. Encoding is not
  the cause (both number the post-shift types LIN 0, NONLIN 1, REV 2, UNINIT 3; the RTL's 7 is
  `NOT_CAP − 1` wrapped, the emulator's 7 its untagged fallback). On silicon a revoked-but-present handle
  (2) and an empty slot (7) are therefore distinguishable, which is what `sublet.h:175-176`'s model
  says; the emulator collapses both to 7, and phase 13's four expectations encode that. Enforcement on
  use agrees on both machines (s9). Found on the way: QEMU's `LCC` validity selector (imm 0) is a stub
  returning 1 (`op_helper.c:891-893`); nothing in the ports uses it.
* **A byte load after the pool's destroy retired inside the domain** (s3): the Sublet arm's touch
  returned 0x00 where the plain arm reads its own 0xA0 (p3) and the emulator faults the same image at
  the same `lbu` (image+0x66cc) with cause 24 NOT_CAP — because its `ldc` had untagged the reloaded
  pointer. The 0x00 is the port's own `stc zero` fill (`sublet.h:138-142`, run when the revoke hands
  back UNINIT), not hardware. Whether the reloaded base was still TAGGED on the board — which decides
  between "the LSU's node-validity clause (`load_store_unit.sv`, cause 25) never applies below M-mode,
  where ISSUES R-31's 2026-09-10 block already settled the gate from source" and "an untagged base, the
  2026-08-04 NOT_CAP result re-observed" — is read by two diagnostic stages added tonight (stop 10: the
  reloaded pointer's type before the touch, emulator 7 as predicted; stop 11: the type and the touch in
  one run, faults on the emulator): r1b4 read s10 as **CA0180** and r1b5 read s11 as **CB0100** — the
  base is TAGGED (type 1) on silicon, so the LSU let a load through a capability under a revoked node
  retire, the never-before-measured domain-side reading of the M-mode gate. On the deployed
  configuration a data access through a stale pointer inside a domain is not stopped by a trap (s3
  reads the fill, s5 reads the new occupant); capability-manipulating instructions are (s9). The paper's three `tab:safety` rows that say "stops at access" rest on emulator
  evidence — the lead's framing call, raised in the 2026-09-14 report.

Caveats: N = 1 per cell (repetitions 2 and 3 follow); s9 is single-source board evidence; the boots'
S-07 displacement self-test reported itself unproven (it does not touch the marks); the rev-node head
read VOID on r1b2 (the nginx probes mint tens of nodes each, so exhaustion is not a live concern, but
it is not measured).

**Boot r1b3 (21:00–21:15), group 3.** s2 `d049522634d2b111` @0x10000 → **C20000** (pre-registered
C20000). The 14-phase nginx subpool test `f91bb7a72096e043` @0x90000 → **0D3E04** against the emulator's
0E3E00: 62 checks ran, four failed, the first in phase 13 — the four `sublet_type(...) ==
SUBLET_TYPE_NONE` checks after the two-level withdrawal (the mechanism above); the neighbour's bytes and
the block's extent held. The PostgreSQL subpool test `91d23730153d6a18` @0x110000 (GOOD on QEMU) did
**not enter**: trap log `0x99` = mcause 25, mepc 0x81A00044 − DBAS 0x81A00000 = image+0x44, the
`delin gp` that opens `test` in `my_first_domain/start.S` — cause 25 is "operand is not a capability"
(a wrong capability type would be 27, the S-15 reading), and the source says why: the PostgreSQL
images carry no `.capstone_gp_initdesc` section, so the loader packs a globals offset of 0 and the
monitor carves no gp at all (`sbi_capstone.c:1123-1126`); the nginx images are linked by
`link-gpfree.ld`, which places that descriptor, and enter (ISSUES M-8, mechanism corrected from
source on 2026-09-15 — the first write-up's "gp arrives already non-linear" was an analogy the
cause number refutes). Recorded `unsupported` (implementation-unavailable); the fix is
the port's. The hierarchy test (`7284f2f8db444e87`, the same glue) and s5 were behind it and run in
boots r1b4/r1b5.

**Boot r1b4 (23:34–23:55, after a two-hour wait for the machine memory lock held by another project's
build).** The diagnostic stage s10 (`ccd06246ba515b4a` @0x390000, board-lane addition: the reloaded
stale pointer's type before the touch, packed with the address's low byte) → **CA0180** on silicon
against **CA0780** on the emulator: the pointer reloaded from its stack slot after the pool's destroy is
**tagged, type 1 (non-linear)**, on the RTL, and untagged (7) on the emulator. So stop 3's byte load
went through a tagged capability whose node was revoked, and the LSU let it retire: the node-validity
clause is inapplicable below M-mode, as ISSUES R-31's 2026-09-10 block derived from source — a
domain-side measurement, not the 2026-08-04 untagged-base result re-observed. The hierarchy test
(`7284f2f8db444e87` @0x190000) did not enter: trap log `0x99` (mcause 25), mepc 0x81A00044 = image+0x44,
the same `delin gp` (M-8, confirmed on a second image). The banner count of this run's summary read 0
because the console split "OpenSBI v" across two UART chunks; the kernel banner is there once, and the
control returned after this run's own `load_image`.

**Boot r1b5 (23:58–00:1x).** s11 (`5d3a8cc4cbd4913a` @0x390000, the type read and the touch in ONE run;
faults on the emulator like stop 3) → **CB0100**, exactly as pre-registered: the reloaded pointer is
tagged type 1 and the byte load through it retired with 0x00 — tag present, load retired, no trap, in one
mark. Then s5 (`d453bbc16109b690` @0x310000, the reused-read on the protected arm, FAULT on the
emulator) → **C5005B**: after the same address was handed to a new object, the old pointer read the new
occupant's first byte 0x5B on silicon, exactly what the plain arm reads (p5). This is the sharpest form
of the finding: on the deployed configuration a stale pointer inside a domain reads another object's
data, and nothing traps.

**Bundle.** `experiments/results/S1S2/` in the paper repository's record shape (one record per attempted
cell and repetition; `points.csv` the full 19 × 3 matrix; the cause numbering note in the manifest: the RTL
numbers capability causes 25–31 (`riscv_pkg.sv`), the emulator from the spec base, so causes are compared
by name).

**Bundle.** `experiments/results/S1S2/` in the paper repository's record shape (one record per attempted
cell and repetition; `points.csv` the full 19 × 3 matrix; the cause numbering note in the manifest: the RTL
numbers capability causes 25–31 (`riscv_pkg.sv`), the emulator from the spec base, so causes are compared
by name).

**Bundle.** `experiments/results/S1S2/` in the paper repository's record shape (one record per attempted
cell and repetition; `points.csv` the full planned matrix; a differing mark is `completed` with
`oracle.match=false`, a returning FAULT cell `unsafe-success`, an image that does not enter
`unsupported`; the RTL's cause numbers are named, the emulator's differ). The QEMU pre-run of E2 the
same evening: cell ⑥ (`ceeded2533a74bce`) at `--arena 2097152` counts **692,392,094** (+0.339 % on the
1,419,584 arena's 690,051,663, re-run the same minute and reproduced exactly), `HEAP 1344064` — which is
**the tables region, not a payload heap** (RETRACTED 2026-09-15 01:00, see §7s: the first reading of this
line said "the port carves 64.1 % of the arena for memsys5's heap"; the Sublet-patched `memsys5Init`
says "the pool is the grant, linear, from the level below; the configured heap holds only the tables
beside it: control bytes, links, one capability per atom and the handles of the split blocks", and the
`HEAP` token prints `sublet_tables_len` = 41 bytes per 64-byte atom of the pool, `speedtest1_measure.c:
105-119`) — and the node counts move with the pool size (5,568 splits, 37,966 mrevs). And P1's O2 arms exist on QEMU (the compiler lane's
B6 note: the SQLite domain builds and runs at -O1/-O2, C-17 corrected): cell ⑤ at -O2
`d61c8bf784f2bbd1` 330,723,308; cell ⑥ at -O2 `c506694f9f6f6889` 338,496,909 (the -O0 node counts,
unchanged); native at -O2 `b36eb3814c3cefce` 240,654,449 with 25,122 lookasides — all at the oracle.
Their boots (sw79 the -O0 2 MiB arena, sw80a/b the -O2 arms) follow E1's remaining boots.

**Repetitions 2 and 3 (boots sw78 r2b1–r3b5, 2026-09-15 05:00–07:38): the matrix is complete and every
cell reads the same all three times.** Ten boots plus one rerun (repetition 2's boot 4 was refused at
launch by the preflight's control check — the SIGPIPE-under-pipefail false BLOCK of §7s, since fixed —
and rerun last), control 4 and one banner in every boot, no void boot. 63 records, 21 cells × 3
repetitions, **21 of 21 cells identical across the three**: 48 `completed` (the plain arm's seven marks
and the Sublet arm's returning marks, including the two that differ from the emulator by the type-2
reading), 6 `unsafe-success` (s3's touch after destroy retiring through a tagged stale pointer and
s5's reused read returning the new occupant, three times each — the domain-side reading of the
M-mode gate is now a repeated measurement), 3 `enforced-fault` (s9, mcause 26 at the same `revoke`
in every boot), 6 `unsupported` (the two PostgreSQL images not entering, M-8, every time). The bundle
generator now joins the transcript's chunk seams before reading a mark (a mark's digits can straddle
two UART chunks; repetition 3's boot 3 printed the subpool test's mark across one, and the driver's own
summary read "no result line" while the transcript held 0D3E04); its regression check is that
repetition 1's 21 records are unchanged. **Bundle:** `experiments/results/S1S2/sw78-rep1-3/`
supersedes `sw78-rep1` on the local board branch (paper worktree commit db99ad2, `make
experiments-check` passing); generator and cell table at `capstone/ports/nginx/e1-bundle/`.

**Retrospective on the seam (08:10, no board time): how far back the split-line reading reaches.** The
paper lane asked whether earlier "no result" or entry-stall classifications could be marks lost at a
chunk seam. Every archived run directory (85 with a transcript) was re-read with and without
seam-joining and the drivers' own summaries were listed for declared absences. Result: **split result
lines are common — 63 (directory, kind) cases across 40 boots — and in FIVE boots the control rung's
own `RESULT k800 retval=4` was readable only after joining (sw55, sw65, sw74, sw74b, sw78 r3b4), where a
summary-only reader would have called the boot VOID.** No recorded verdict changes: sw74/sw74b's
controls were read from the transcript at the time ("sw74b carries the control"), sw55's §7h reading
was taken from the transcript, sw65 was void on other grounds, and r3b4 is read by the fixed
generator; the only "no result line" summaries are the control rung's row in the nginx mark table
(its result lives elsewhere) and r3b3's subpool cell, recovered above. No cited number is a truncated
fragment: for every boot with a split cycle line, each value the doc cites appears in full in the
joined transcript (the uncited ones are the native arm's duplicate `SPEEDTEST1-CYCLES` line beside the
cited `BASELINE-WARM`, or sw74b's uncited repeat). Entry-stall classifications are drawn from the
monitor's share markers by the watchdog, not from a domain's result line, so they are not exposed to
this. Registered as M-11: the transcript is the record, a driver's summary is a view, and the seam
join precedes any line-based read.
M-11 is GATED the same afternoon (registry): one module (`fpga_driver/transcript.py`, positive control
`test_transcript.py`) that every driver summary and the watchdog read through, replayed over the archive
with only the predicted recoveries as deltas — and two more findings on the way: `boot.txt` carries no boot
banner (the R1 drivers' "must be 1" was a structural zero every boot), and `ENTRY-STALL` lives only in
`watchdog.log`.

### §7s — E2 of the Sublet-paper plan: cell ⑥ at P1's matched backing limit (boot sw79, 2026-09-15 00:08–00:19)

**What ran.** One boot, the E2 shape of the plan: control `k800` → cell ⑥ (the Sublet arm, image
`ceeded2533a74bce`, the same program as sw74/sw75's row) run by the readback host `2c9e82d101b48160`
with `--arena 2097152 --tables 1750285 --testset main --size 1 --verify` → control → the RR probe.
Bitstream `caplifive_r30r31_1bfff7776`, monitor `4274268`, module `d04bd83`, firmware
`152f525ddf43`. P1's rule is one backing limit held constant across arms; cell ⑤ (memsys5 + pool,
sw75) has a 2 MiB static heap, so the Sublet arena is set to 2 MiB — a host argument, no new image.
Pre-registered in the driver header before the boot: retval 4; `112006 38bb59fd`; `HEAP 1344064`;
`sublet: split=5568 mrev=37966 delin=32565` (the QEMU pre-run's counts at this arena, §7r); cycles
2,803,660,693 ± 1 % (the QEMU count 692,392,094 at sw74's CPI); teardown `released pool rc=1`,
RCLM 0 → 1, no RCPR/RCSH/RCRE; probe `ALEN:00200000`, `RR/done`.

| arm | read |
|---|---|
| control before | `RESULT k800 retval=4` |
| cell ⑥ `--arena 2097152`, `--size 1` | `Verification Hash: 112006 38bb59fd`, `HEAP 1344064 DROPPED 0 RC 0`, **`SPEEDTEST1-CYCLES 2812763422`**, `sublet: split=5568 mrev=37966 delin=32565 revoke=37966 init=5401`, `released pool rc=1`, RCLM `00000000` → `00000001` |
| control after | `RESULT k800 retval=4 cycles=4436` |
| probe | `ALEN:00200000`, `RR/share-A-returned`, `RR/share-B-returned`, `RR/done`; `share-trap` 0 |

One boot banner after this run's `load_image`; runner rc = 0 after 661 s; no HARD STOP / ENTRY-STALL.

**Readings.** 2,812,763,422 cycles is inside the band (+0.32 % of the predicted centre), every
pre-registered token matched. CPI against the QEMU count at the same arena: 4.0624. Against the
1,419,584-arena reading (2,794,183,730, sw74) the 2 MiB arena costs +0.66 % on silicon where QEMU's
count moved +0.34 % — the extra 87 splits and 92 mrevs the larger carve produces, plus whatever the
larger heap does to the caches. **P1's `protection_cost` at size 1 on the matched backing limit:
⑥/⑤ = 2,812,763,422 / 2,551,483,818 = 1.1024** (the two-geometry value of the CONFIGURATION block
was 1.0951). Label: bounded-prototype diagnostic, `-O0`, size 1, single run (P1's five runs over three
boots are still owed; the -O0 row is a diagnostic under P1's own rule, and the -O2 arms are on the
board next).

**What "matched" means here, exactly — corrected 2026-09-15 01:00 (RETRACTION of the first
reading of `HEAP`).** The first version of this paragraph, and §7r's E2 pre-run sentence, read
`HEAP 1344064` as "the port carves 64.1 % of the arena for memsys5's heap" and concluded the pair
still compared a 1.34 MiB heap with a 2 MiB one. That is wrong, from the primary source: the
Sublet-patched `memsys5Init` (the cell ⑥ build's `sqlite3-capstone.c`, "The pool is the grant,
linear, from the level below. The configured heap holds only the tables beside it: control bytes,
links, one capability per atom and the handles of the split blocks") serves EVERY payload
allocation from the pool — the whole `--arena` grant — and keeps its tables in the `--tables` region;
the `HEAP` token in the Sublet build prints `sublet_tables_len` (`speedtest1_measure.c:105-119`,
`SPEED_ARENA_LEN`), which is `((atoms+15)&~15) + 8·atoms + 16·atoms + 16·(atoms+32) + 64` for
`atoms = pool/64` — 1,344,064 for a 2 MiB pool (32,768 atoms) and 911,104 for the 1,421,312-byte pool
the #3 module makes of a 1,419,584 request (22,208 atoms; R-33's rounding — exactly 1,419,584 would
give 910,008, the figure in the 2026-09-14 material, so the pre- and post-re-base Sublet arms did not
hold the pool constant to the byte: 1,728 bytes apart). The "64.1 %" is 41 bytes of tables per
64-byte atom, not a carve. So at `--arena 2097152` the Sublet arm's payload
backing is 2 MiB, the same as cell ⑤'s 2 MiB static heap; what still differs is that ⑤'s memsys5
keeps its own control bytes and links INSIDE its 2 MiB (~1.6 % of it: one byte per atom plus the
link array) while ⑥'s 1,344,064 bytes of tables live outside the pool — a memory-ledger entry for
M3, not a payload-capacity difference. The state doc's "configuration vs discipline" caveat closes
to that sentence. Two consequences: the ⑤ᴳ "heap sweep" of 2026-09-14 (a plain arm at static heaps
of 910,008 … 1,572,864, "⑥'s 910,008 cannot be reached by the knob") was chasing the same
misreading — its result stands as a fact about plain memsys5's minimum heap for `main --size 1`
(in (1.25, 1.5] MiB), but it was never the matched pair it was framed as; and a 2026-09-15 00:29
QEMU pilot of ⑤ at a 1,344,064-byte static heap (`ba2778a05ffe1d5c`, made before the misreading was
found) aborts on memsys5 exhaustion (`__CAPSTONE_SPEEDTEST1_ABORTED__`), which narrows that minimum
to (1,344,064, 1,572,864] and is otherwise moot. The QEMU count of the -O2 Sublet image at this arena, for
sw80b's denominator: `c506694f9f6f6889` at `--arena 2097152` → **340,817,186** (+0.69 % on its
1,419,584-arena count 338,496,909), `HEAP 1344064`, `sublet: 5568/37966/32565` — the same counts as
the -O0 image at this arena, the oracle hash, 2026-09-15 00:10.

**Boot sw80a (00:23–00:33): P1's cell ⑤ and native arms at -O2.** Control → cell ⑤ at -O2
(`d61c8bf784f2bbd1`: memsys5 + lookaside `1200,40`, 2 MiB static heap, `SQLITE_OPT_LEVEL=-O2`, read by
the readback host `2af56927aaf907e9`) `--testset main --size 1 --verify` → control → native at -O2
(`b36eb3814c3cefce`, the plain riscv64 build of the same translation unit, `warm --testset main
--size 1 --verify --stats`). Pre-registered: retval 4 twice; cell ⑤ `112006 38bb59fd`, `HEAP 2097152
DROPPED 0`, cycles in 1.06–1.62 G (CPI 3.2–4.9 on the QEMU count 330,723,308); native `112006
38bb59fd`, `Successful lookasides 25122`, warm cycles in 0.72–1.20 G (CPI 3.0–5.0 on 240,654,449).

| arm | read |
|---|---|
| control before | `RESULT k800 retval=4` |
| cell ⑤ at -O2 | `Verification Hash: 112006 38bb59fd`, `HEAP 2097152 DROPPED 0 RC 0`, **`SPEEDTEST1-CYCLES 1167116810`** |
| control after | `RESULT k800 retval=4 cycles=4436` |
| native at -O2 (warm) | `Verification Hash: 112006 38bb59fd`, `Successful lookasides: 25122`, **`BASELINE-WARM CYCLES 856450080 INSTRS 253525314`** |

One boot banner after this run's `load_image`; no HARD STOP / ENTRY-STALL. CPI: cell ⑤ 3.529, native
3.559 (both inside their bands). **cell ⑤-O2 / native-O2 = 1,167,116,810 / 856,450,080 = 1.3627** —
the capability-domain cost of SQLite's own memsys5 + lookaside arm at -O2, against the same pair at
-O0, sw75's cell ⑤ over sw74's lookaside-ON native, 2,551,483,818 / 2,108,202,651 = 1.2103. Both sides
retire far fewer instructions at -O2 (native: 253,525,314 instructions here), and the capability
ABI's share of what remains is larger. Labelled the same way as the -O0 row — bounded-prototype
diagnostic, size 1, single run — and, unlike the -O0 row, at the optimisation level P1 asks for. The
Sublet arm at -O2 (sw80b) follows.

**Boot sw80b (00:36–00:46): cell ⑥ at -O2 — returned at the oracle, and its Sublet counters are NOT the
emulator's.** Control → cell ⑥ at -O2 (`c506694f9f6f6889`, `SQLITE_OPT_LEVEL=-O2 SPEEDTEST1_SUBLET=1`, stack
declaration 385,024) `--arena 2097152 --tables 1750285 --testset main --size 1 --verify` by the readback host
`2c9e82d101b48160` → control → the RR probe. Pre-registered: retval 4 twice; `112006 38bb59fd`; `HEAP
1344064`; `sublet: split=5568 mrev=37966 delin=32565` (the emulator's counts for this image at this arena,
00:10); cycles 1.09–1.67 G (CPI 3.2–4.9 on 340,817,186).

| arm | read |
|---|---|
| control before | `RESULT k800 retval=4 cycles=4540` |
| cell ⑥ at -O2, 2 MiB arena | `Verification Hash: 112006 38bb59fd`, **`SPEEDTEST1-CYCLES 1520327895`**, **`sublet: split=8654 mrev=41293 delin=32638 revoke=41287 init=8649`**, `released pool rc=1`, RCLM +1 (the `HEAP` token straddled two UART chunks in this transcript and is not quoted) |
| control after | `RESULT k800 retval=4 cycles=4526` |
| probe | `ALEN:00200000`, `RR/done` |

One boot banner; runner rc 0; no HARD STOP / ENTRY-STALL. The cycles are inside the band (CPI 4.461 on the
emulator's count) and the verification hash is the oracle's, so the SQL results are identical — but the
allocator's revocation bookkeeping took a different path on silicon than on the emulator for this image:
+3,086 splits, +3,327 mrevs, +73 delins, +3,321 revokes, +3,248 inits, where the -O0 image at the same arena
reproduced the emulator's five counters exactly on the board (sw79) and the -O2 image reproduces them on
the emulator. The pattern (splits ≈ inits, mrevs ≈ revokes, both ≈ +3.1–3.3 k) is ~3,100 extra
split-then-merge cycles of the buddy allocator, i.e. a different free-list history, not a different
workload. **1,520,327,895 is recorded and is NOT citable as ⑥'s -O2 protection cost until this is
understood**; the patched `memsys5Free` branches only on `aCtrl` bytes (plain loads), so Q-11's type-read
divergence is not on the path. Two hypotheses, separated by boot sw81 (the same image, same arena, same
host, launched 00:53): (a) a deterministic RTL-vs-emulator divergence the -O2 code exposes — the counters
repeat sw80b's; (b) a run-to-run hazard of the R-29 class (a plain store to a granule's high word right
before a 128-bit `ldc` returning it stale) that -O2's tighter scheduling triggers — a third set of
counters. The -O1 image follows on the emulator and then the board.

**Boot sw81 (00:52–01:02): the same -O2 image again — the counters REPEAT sw80b's exactly.** Control 4 →
cell ⑥ at -O2 (`c506694f9f6f6889`, the same host, arena, arguments) → control 4 → probe (`RR/done`), one
boot banner: `Verification Hash: 112006 38bb59fd`, **`SPEEDTEST1-CYCLES 1520848707`** (+0.034 % on sw80b's
1,520,327,895), **`sublet: split=8654 mrev=41293 delin=32638`** — the same three counters to the unit.
So the divergence is DETERMINISTIC: the -O2 image runs one allocator history on the RTL and another on
the emulator, every time, and hypothesis (b) (a run-to-run hazard) is out for this image. The
discriminating figure is the smallest one: `delin` moves by +73, and `delin` is incremented only by
`sublet_take`, so the board handed out 73 more objects than the emulator for the same SQL results;
the ~3.1 k extra splits and inits are buddy-allocator churn downstream of that (the deltas are against the
emulator's 2 MiB-arena counts, `5568/37966/32565`; against its default-arena counts, `5481/37874/32565`,
the split and mrev deltas move by 87 and 92 while `delin` stays +73 — the emulator's `delin` is 32,565 at
both arenas, so the workload requests the same objects whatever the pool geometry, and the +73 is a
statement about allocation events, not geometry). Next: sw82 (the -O1
image `902822a8f303dbaa`, emulator 346,344,966 at this arena with the emulator's counters) says
whether it is -O2-specific; then a software bisection (the SQLite build's patch hooks can mark the
memsys5/sublet functions `optnone` inside an otherwise -O2 image: if that image matches the emulator
on the board, the divergence is in the allocator's own codegen) narrows it to an instruction sequence
for the RTL oracle. The emulator's -O0 and -O2 records at this arena both read all five counters
`5568/37966/32565/37966/5401` (`arena-2097152.log`, `c6o2-2mib.log`), and sw79's board line reads the
same five for the -O0 image.

**Boot sw82 (01:04–01:14): the -O1 image diverges IDENTICALLY.** Control 4 → cell ⑥ at -O1
(`902822a8f303dbaa`, `SQLITE_OPT_LEVEL=-O1`, emulator 346,344,966 at this arena with the emulator's
counters) → control 4 → probe, one banner: `Verification Hash: 112006 38bb59fd`, **`SPEEDTEST1-CYCLES
1553040466`** (CPI 4.484, in band), **`sublet: split=8654 mrev=41293 delin=32638`** — the same three
counters as the -O2 image's two boots, to the unit. So the divergence is not -O2-specific and not a
scheduling-distance effect (the -O1 and -O2 images schedule differently and R-29's shape is absent
from both, scanned 01:1x: zero `sd`→`ldc` same-granule pairs within two instructions in either, eleven
low-word pairs in the -O0 image as the scan's positive control): it is a deterministic semantic
difference between the RTL and the emulator in code that -O1 and -O2 emit and -O0 does not, reached
at exactly the same 73 allocation events in both optimised images. The optnone bisection is next: the
memsys5 functions compiled without optimisation inside an otherwise -O2 image, on the emulator for
its counts and then one boot — if the counters return to the emulator's, the site is in the
allocator's own optimised code and the per-function bisection follows; if not, it is in SQLite's
callers (the 73 extra `sublet_take`s would then be 73 extra allocation REQUESTS, and the per-test
localisation through the A1 hook's test boundaries is the tool).

**Bisection arm A (boot sw8x-optA, 01:39–01:49): the allocator set is EXCLUDED.** The -O2 image with
the twenty functions that touch a Sublet primitive or belong to memsys5 (`memsys5CarveUnsafe/
FreeUnsafe/Init/MallocUnsafe/Parent/Unlink/Link/Malloc/Free/Realloc/Size/Roundup/Log/Shutdown`,
`sqlite3DbFreeNN/DbMallocRawNN/DbNNFreeNN`, `sqlite3MallocLinear`, `sqlite3_sublet_grant/pool`) compiled
`optnone, noinline` (`SQLITE_OPTNONE_FUNCS`, verified on all twenty definitions), image
`edac11e54d2b0a09`, its own emulator counts 345,603,485 at the default arena and 347,936,559 at 2 MiB
with the emulator's counters `5568/37966/32565/37966/5401`: on the board, controls 4 and 4, `112006
38bb59fd`, **`SPEEDTEST1-CYCLES 1600582499`** (CPI 4.60 on its own emulator count), `HEAP 1344064`,
**`sublet: split=8654 mrev=41293 delin=32638 revoke=41287 init=8649`** — sw80b's counters to the unit.
So compiling every function that executes a Sublet primitive, and the whole of memsys5, as -O0 code
inside the -O2 image changes nothing: the divergence is not in the allocator's own codegen, the halves
(`9a8d8b93f6869fac`, `cfdde8ab0f470435`, built with the emulator's counters) do not need boots, and the
73 extra `sublet_take`s are 73 extra requests REACHING memsys5 from code outside that set. Two ways
that can happen with identical SQL results, and the next boot separates them: (a) 73 extra
allocation calls from SQLite's callers (a size or count computation in optimised core code that
reads differently on the RTL); (b) the same calls, but 73 more of them MISSING the lookaside and
falling through to memsys5 (the lookaside's free list and slot accounting under the port). The
`Successful lookasides` counter distinguishes them and needs no new image: the -O2 image again with
`--stats` (boot sw8x-o2stats, queued after R1 boot 2; the emulator's count for this image with
`--stats` is being taken first). If the board's lookaside hits are the emulator's minus ~73, (b);
if equal, (a) and the per-function bisection moves to `malloc.c`'s size deciders and the
`StrAccum`/`VdbeMem` growth paths. Each board reading here is against the emulator count of ITS OWN
image hash, never against another build's.

**Boot sw8x-o2stats (02:11–02:21): the -O2 Sublet run on silicon had NO lookaside — pre-registered at
02:15 from the counters alone, read exactly.** The same image `c506694f9f6f6889` (`--stats` is a host
argument; there is no second build) at the 2 MiB arena: control 4, `112006 38bb59fd`, **`SPEEDTEST1-CYCLES
1521280360`** (CPI 4.463 on this image's own `--stats` emulator count 340,864,115), one banner, and the
statistics block beside the emulator's for the same image and arguments:

| `--stats` line | emulator | board |
|---|---|---|
| Successful lookasides | 25,010 | **0** |
| Lookaside size faults | 157 | **0** |
| Lookaside OOM faults | 0 | 0 |
| Lookaside Slots Used | 1 (max 154) | **0 (max 0)** |
| Pager Heap Usage / Largest Pcache Allocation | 315,200 / 4,592 | 315,200 / 4,592 |
| Page cache hits / misses / writes | 31,797 / 0 / 0 | 31,797 / 0 / 0 |
| Schema Heap Usage / Statement Heap Usage | 16,448 / 0 | 16,448 / 0 |
| `sublet:` split / mrev / delin / revoke / init | 5568 / 37970 / 32569 / 37970 / 5401 | **8654 / 41297 / 32642 / 41291 / 8649** |

Every Sublet counter is sw80b's plus the four takes `--stats` itself adds on the emulator (+0/+4/+4/+4/+0
on both machines), and the lookaside lines say what the counters had already said: the database ran
with **zero lookaside slots** (`nSlot = 0`, so no request was ever tested against a slot, and neither
fault counter could move), and the 32,642 takes are every allocation of the run served by memsys5.
This is neither of the two readings pre-registered at 01:49 (73 extra requests; 73 requests missing
the lookaside): it is a fifth branch, found by decomposing the counters before the boot (02:15 note in
the run directory, and the paper lane's sharper form of it):

* From `sublet.h` and the port's call sites, `split` = buddy splits (each preceded by a `sublet_handle`,
  which counts `mrev`) + carve splits (`sublet_carve`, no handle), `mrev` = buddy splits + takes + linear
  takes, `delin` = takes alone (memsys5 mallocs AND lookaside hits both go through `sublet_take`).
  Emulator: 5,400 buddy + 168 carve (the 1200,40 lookaside is rounded by `memsys5Size` to 64 KiB =
  41 big + 127 small slots, and every carve splits) + 1 linear take — exact. Board (8,654 / 41,293 /
  32,638): `carve = linear − 1`, so **at least one linear take happened and the carve count is 0, 1 or
  2 for any plausible number of linear takes, against 168** — the lookaside block was taken and not
  carved. And `delin` 32,638 = 7,555 (the emulator's memsys5 requests; the census read 7,560) +
  25,010 (its lookaside hits) + 73 — the 73 are the requests the lookaside absorbs in place (a
  `sqlite3DbRealloc` of a slot-sized object returns the slot) and memsys5 must serve afresh; the
  +3,254 buddy splits, merges and fills are the buddy allocator absorbing 25,000 small requests.
* One sub-prediction of the 02:15 note MISSED: it expected `Schema Heap Usage` well above 16,448, and
  the board reads exactly 16,448. That was a wrong reading of SQLite's accounting, not of the story:
  `SQLITE_DBSTATUS_SCHEMA_USED` sums `sqlite3DbMallocSize` over the schema's objects whichever
  allocator holds them (a lookaside slot counts at its slot size), so it cannot separate the two.
  Recorded as missed.

**What it means for the numbers already on record.** sw80b/sw81's 1,520 M cycles, sw82's -O1 1,553 M and
arm A's 1,600 M are all **lookaside-off** Sublet runs; ⑤-O2 (sw80a, 1,167 M) is a lookaside-on memsys5
run (its lookaside state on the board is inferred from the stock `setupLookaside` it compiles, not
read — a `--stats` boot of `d61c8bf784f2bbd1` reads it and is queued behind the R1 boots). So the
⑥/⑤ ratio at -O2 is not a Sublet-vs-memsys5 comparison on matched configurations and is NOT cited;
the -O0 pair (sw79, 1.1024) is, its counters being the emulator's.

**Where the divergence now sits.** Not in the allocator (arm A), not in 73 requests from the core: the
port's `setupLookaside` ended with `pStart = 0` on the board after a successful linear take — the
function's -O1+ code takes its "no lookaside" exit on the RTL and its "lookaside" exit on the emulator
from the same instruction stream. Its -O2 body (0x26518, 0x5ac bytes, 371 lines disassembled) inlines
`sqlite3MallocLinear` and `sqlite3MallocSize` and, where the -O0 code moves every pointer through
memory (`stc`, then `ld` of the cursor word), does four things in registers: it tests pointers by the
integer view of a capability register (`addi rd, rs, 0` then `beqz` — the `aSlot == 0` test at
0x26844 is the one that routes to `sqlite3_free(pStart); pStart = 0`), it passes the block's base as
the pointer argument through `movc` of an integer register (`lcc s3, t0, 3` … `movc a0, s3`), it
compares `p` against `aSlot + nBig` by the integer views of two capability registers (`beq a5, a4` at
0x268d0), and it stores integers into pointer fields with `stc` of an integer register and with two
`sd`s. On the emulator the integer view of a capability register is its cursor
(`helper_cslcc`: `val.scalar` aliases `val.cap.bounds.cursor`); what the RTL's integer datapath reads
from a register holding a tagged capability, and whether `split`/`mrev`/`cincoffset`/`movc` leave the
cursor where the emulator does, is the rtl-oracle question in flight.

**Arm C, pre-registered.** Image `2b9e4d0d3ed523c9`: the -O2 build with `SQLITE_OPTNONE_FUNCS=
"setupLookaside"` alone (one definition marked, count-verified); on the emulator at the default arena
338,503,051 cycles, `HEAP 911104`, `sublet: split=5481 mrev=37874 delin=32565` — the -O2 image's own
default-arena counters, so the attribute changes no count there; its 2 MiB pass is being taken and
the boot follows (queued ahead of R1 boots 3–8). Readings: **`5568/37966/32565/37966/5401`** (or this
image's own 2 MiB counters) → the site is inside `setupLookaside`'s optimised code and the 371 lines
are the whole search space; **`8654/41293/32638/41287/8649`** → outside it, and since arm A already
holds the callees at -O0, the next arm is the -O2 code the `aSlot` allocation runs through
(`sqlite3MallocZero`/`sqlite3Malloc`/`mallocWithAlarm`), whose `aSlot == 0` verdict is the exit taken.

**The mechanism (02:45, from the RTL and emulator sources, the -O2 disassembly and the registry) — C-32,
live; Q-04 masking it; no spec ruling.** The rtl-oracle's reading, verified line by line by the paper lane:
the RTL's `MOVC` writes `cnull` into its SOURCE whenever the source is not a tagged non-linear capability
(`capstone_flu_unit.anvil:6-27`; MOVC raises no exception), while capstone-qemu nulls the source only
when it is tagged and not copyable (`op_helper.c:570-586`, `rs1_v->tag && !captype_is_copyable`). The two
disagree on exactly one case: an UNTAGGED source — a plain integer — is destroyed by `movc` on the RTL
and kept on the emulator. In the port's `setupLookaside` at -O2 the block's base is an integer (`lcc s3,
t0, 0x3` at 0x2677c, the port's `(void*)base`), the pointer argument to `sqlite3MallocSize` is
materialised by **`movc a0, s3`** (0x2679c), and `s3` is read again for the `if (pStart)` test (`mv a0,
s3; bnez a0` at 0x267f0) and, on the free path, moved again (0x26a20/0x26a4c): on the RTL `pStart` reads
0 after the copy, the function takes its no-lookaside exit, and the `sqlite3_free(pStart)` on that path
frees a null — the block is taken and never freed, which is the arithmetic's "one linear take, six
unrevoked handles at the end" to the letter. At -O0 the same cast goes through memory (`stc` of the
integer register, `ld` of the cursor word) and no `movc` source outlives its copy. The registry already
held every piece: **C-32** ("`MOVC` is emitted for an integer-bridged (untagged) pointer where a plain
`mv` would do", open since 2026-09-10 with its two fix designs pending the lead), **Q-04** (the emulator
side; its 2026-09-10 ruling that "the spec sides with the RTL" was RETRACTED the same day — whether a
scalar source must be consumed is an open spec question, the lead's, and nothing here rules it; the
heading now says so), and **C-46** (the machine model treats the source as a pure use; its "only where
a read of the source outlives the movc" bound is this instance). I nearly re-made Q-04's retracted
ruling from the same spec paragraph before reading the registry — caught before it was written
anywhere; recorded because it is the second time that paragraph has produced it.

**How wide is it — a static bound over the corpus (`capstone/tests/movc-cfg-scan.py`, control-flow-graph reachability
per function: a `movc rd, rs`, rd ≠ rs, whose source has an integer-producing reaching definition and
is read again on some path before being redefined; tagged-ness is dynamic, so this is necessary, not
sufficient).** Positive control: the live site is found in both optimised images (integer-only at -O2;
"mixed" at -O1 only because the failure path's `movc s2, zero` counts as a capability definition in the
classifier). Per image, of ~17,000 `movc` with distinct operands and ~10,000 whose source is read
again (tagged pointer copies, the normal case): Sublet -O2 **4 sites** (`setupLookaside` ×2 — the live
one and its free path; `main`+0x3aab4, mixed; `renameResolveTrigger`+0x10b5b8, a self-loop on the ALTER
TABLE path); Sublet -O1 4 (`setupLookaside` ×2, `main`, `whereLoopAddBtreeIndex` behind a call); arm C
2 (`main`, `renameResolveTrigger` — `setupLookaside` gone, as its -O0 body predicts); cell ⑤ -O2 **2**
(`main`, `renameResolveTrigger`); Sublet -O0 **0**; native -O2 has no `movc` at all. So it is one live
site plus a handful of candidates, not a class — with the caveat that the `main` candidate sits in the
domain's own `main` in every optimised image, ⑤'s included, and has not been read. The standing
methodological constraint, which outlives this bug: **an emulator pass of an optimised image cannot
stand in for the board on any path that casts integers to pointers, until Q-04 and C-32 are resolved**;
an optimised image's board result needs an emulator-independent check (here the port's counters and
`--stats`). (Generalised 2026-09-15 afternoon, §7w: with Q-12 the divergences now exist in BOTH
polarities — the RTL nulls where the emulator keeps (Q-04/C-32) and the emulator keeps where the RTL clears
(Q-12) — so **neither machine can be assumed conservative relative to the other**; a reader's usual defence,
treating the stricter side's result as a bound, is not available here.)

Three readings of the candidate list (paper lane's questions, 03:00). (1) The ⑤ prediction now rests on
two independent lines: stock `setupLookaside`'s `pStart` is a tagged non-linear pointer, which `movc`
copies without touching on both machines (source), AND the scan finds no qualifying site in that
function in the ⑤ -O2 image — so the ⑤ `--stats` boots confirm a doubly-supported prediction, and a
zero there would be a sharp conflict rather than a surprise. (2) `renameResolveTrigger` is dormant BY
WORKLOAD, not by reachability: the main testset does run `ALTER TABLE z2 ADD COLUMN` (test 210), whose
rename check reaches that function only per trigger, and the main testset defines no trigger
(`testset_trigger` does) — it becomes live under a different testset or any schema with triggers.
(3) The `main` site (`movc a1, s5` before one call, `mv a1, s5` before a later one; `s5` holds a
pointer in one phase of `main` and integers in others, hence "mixed") is UNREAD: whether an integer
definition reaches that copy on the executed path is the one open item on ⑤'s -O2 numbers, handed to
the compiler lane with the scan — and then read (03:10): both calls the copy feeds are `fatal_error`
(0x30178, resolved from the `auipc`/`addi` pairs), so the site lies on `main`'s error-exit paths and is
dormant for every run that completes; a firing there could only misprint a fatal message. Every
non-lookaside line of the ⑥ -O2 `--stats` block equalled the emulator's, which bounds what a firing
elsewhere could have changed in that run. (4) The bound has a stated blind channel: the scan classifies
a source only when its reaching definitions are statically integer- or capability-producing; a source
that is a call's return value or a function argument is not classifiable (a callee may return an
integer cast to a pointer, exactly what `sqlite3MallocLinear` does when it is not inlined), and the
-O2 image holds **1,780** such copies that are read again (⑤ -O2 1,781; -O0 556, and the -O0 image reads
clean on the board). So the honest form is: at least one live site, three statically visible
candidates, and a call-return/argument channel of ~1,800 sites per optimised image that static analysis
cannot classify — "not a class" is a statement about the visible channel only. That channel is bounded
EMPIRICALLY, per run, and better than any count could bound it: every board run whose non-lookaside
`--stats` lines (pager heap, cache hits, schema heap, largest pcache allocation) equal the emulator's
is an outcome measurement over the whole channel at once, and two such runs are already on record —
the ⑥ -O2 `--stats` boot, and the -O0 image with 556 such sites of its own, which reads exactly the
emulator's counters. The ⑤ `--stats` boots bound 1.3627 the same way: if their hits read ~25,010 and
their other lines match, none of ⑤'s 1,781 sites broke that run, whatever they are.
The compiler lane's independent workload (the B6 memsys5 images) gives the same bucket: -O0 556 —
identical to this port's -O0 count, so the bucket is shared amalgamation and support code, not anything
port-specific — and -O1/-O2 1,980/1,818 beside this port's 1,780. The honest residual on C-32's exposure
is therefore the ~1,300 sites an optimised build adds over -O0, and the sub-case that bucket can hide is
exactly the observed one with a CALL in place of the inline-asm `lcc`: a callee returning an integer the
caller casts to a pointer. Narrowing it is interprocedural (resolve the direct callee, classify its
return register) and is deferred until the lead's choice turns on the number.

**Arm C is therefore a prediction, not a bisection**, and is queued with the ⑤ `--stats` boots behind
R1 boot 3 (arm C's first launch at 02:25 was refused by the preflight's control check on a control it
had passed fourteen minutes earlier and passes by hand; the same refusal took R1 boot 5 at 03:45 —
two unexplained false BLOCKs in twelve gate runs tonight, each followed by a GO on the next run with
nothing changed. What was tried and did not reproduce it: an early `grep -q` exit SIGPIPE-ing `sed`
under `pipefail` (the control row sits at byte 2,866 of a 4,941-byte section, so the shape exists, but
2,000 trials under load and a writer forced to outlive grep all returned status 0); a branch switch or
rewrite of the controls file in the shared checkout (none in the reflog, mtime unchanged, one row by
hand every time). The gate now prints, at that refusal only, what it saw rather than what it concluded —
pwd, `PIPESTATUS`, the file's stat, its own row count re-run, the grep and sed binaries, the load —
verified to fire on the negative control; the next refusal is diagnosable, and the drivers' `done`
marker after a refused run is a separate mis-marker to fix.) **Diagnosed at the third refusal (E1
repetition 2, boot 4, 05:51): `pipestatus=[141 0] rows=1` — sed killed by SIGPIPE when `grep -q`
exited on the match, `pipefail` turning that into a BLOCK on a present control.** The mechanism the
by-hand trials could not force (they never let sed be preempted between its two writes); the
gate's own record did. Fixed with `grep -c` (the whole input is read, so the writer always finishes;
the verdict is unchanged, both controls re-verified). Cost tonight: three refused launches, each
rerun. A gate that records what it saw at refusal is what turned "unexplained" into "measured".

**Arm C (boot sw8x-optC2, 02:46–02:57): the prediction holds to the unit.** Image `2b9e4d0d3ed523c9`
(`setupLookaside` alone `optnone, noinline` inside the otherwise -O2 build; emulator 338,503,051 at the
default arena, 340,823,328 at 2 MiB, counters unchanged), controls 4 and 4, one banner, `112006
38bb59fd`, `HEAP 1344064`, **`sublet: split=5568 mrev=37966 delin=32565 revoke=37966 init=5401`** — the
emulator's counters exactly (read from the transcript with the driver's chunk framing and the
monitor's markers removed; the driver's own summary regex loses a line split across chunks) — and
**`SPEEDTEST1-CYCLES 1376190813`** (CPI 4.038 on this image's emulator count), against 1,520,327,895 for
the same code with `setupLookaside` at -O2. Restoring -O0 codegen in that one function, which runs once
at open, puts the lookaside back and removes ~144 M cycles of buddy splitting, merging and filling; so
the site is that function's optimised code, and the mechanism (the block's integer base nulled by the
`movc` that passes it, then re-read) is confirmed end to end: primary sources on both machines, the
disassembly, the counters' decomposition, the `--stats` block and this arm. **What this number is:** the
first -O2 Sublet run on silicon with the lookaside on. Against ⑤ -O2 (sw80a, 1,167,116,810; its own
lookaside state read in the next boot) it gives ⑥/⑤ = **1.1791** at -O2 on matched 2 MiB backing, and
against native -O2 (856,450,080) 1.607 — labelled *bounded-prototype diagnostic, -O2, size 1, one
setup function at -O0 as the C-32 workaround*. **Condition RE-WORDED by the lead's decision of 2026-09-25:**
a pure -O2 ⑥ becomes P1's number once **the live site is removed, whether by the port or by the compiler**, as
verified by all three of:
- `movc-cfg-scan.py` over the image shows no `setupLookaside` site;
- the board reads the same counters as the image's own emulator run (RETRACTED 2026-09-25: "these counters
  (5568/37966/32565/37966/5401)" were arm C's, and arm C predates the 09-18 patch rewrite; see C-32);
- `--stats` reads non-zero lookaside slots on silicon.
The route chosen is D′, a port change that keeps the lookaside base as an integer (see C-32). The paper must
disclose that one port function was changed. (The condition as first written: "only when the bridge is
fixed in the compiler (C-32's design choice, the lead's) and the pure -O2 image reads the same
counters".)

Two readings the paper lane drew from the same numbers, recorded with their caveats. **The compound,
full stack against native**, is what a reader multiplies: 1.2103 × 1.1024 = **1.334** at -O0 (directly
2,812,763,422 / 2,108,202,651 = 1.3342) and 1.3627 × 1.1791 = **1.607** at -O2 (directly 1,376,190,813 /
856,450,080 = 1.6069); both factors rise with optimisation because the native baseline optimises and
the capability work does not, so the -O0 compound understates the stack by 27 points and P1's own rule
already excludes the -O0 replays as timing baselines. **The lookaside's worth under the discipline** is
an incidental measurement: the two -O2 Sublet runs differ only in whether the lookaside survived setup,
and the run without it costs **+10.5 %** (1,520,327,895 / 1,376,190,813 = 1.1047) — a direct reading of
what SQLite's custom allocator layer is worth in time, with the caveat that the arms also differ in one
function's optimisation level (a setup function that runs once per open). Dependency carried with
1.1791: it shares 1.3627's exposure — arm C's lookaside is demonstrably on, so if ⑤-O2 reads
lookaside-OFF in the boot now running, the pair is on-against-off and neither ratio is matched; one
reading settles both claims.

**Boot sw8x-b80s-O2 (02:59–03:10): ⑤-O2's lookaside is ON, and both ratios are matched pairs.** Cell ⑤
at -O2 (`d61c8bf784f2bbd1`, the sw80a image) with `--stats`, the readback host, then native -O2 with
`--stats` as the in-boot positive control; controls 4 and 4, one banner, both arms at `112006 38bb59fd`:

| `--stats` line | ⑤ -O2 on silicon | predicted | native -O2 on silicon |
|---|---|---|---|
| Successful lookasides | **25,010** | ~25,010 | 25,122 (sw80a's 25,122) |
| Lookaside Slots Used | 1 (max **154**) | max ~154 | 1 (max 134) |
| size faults / OOM faults | **157** / 0 | ~157 / 0 | 15 / 0 |
| Pager Heap / page cache hits | 315,200 / 31,797 | | 301,056 / 31,797 |
| Schema Heap / Largest Pcache | 16,448 / 4,592 | | 9,920 / 4,368 |
| `SPEEDTEST1-CYCLES` | **1,166,594,074** (−0.045 % on sw80a's 1,167,116,810; CPI 3.527) | | warm 856,305,453 (−0.017 % on sw80a) |

The prediction (source: stock `pStart` is a tagged non-linear pointer; scan: no qualifying site in ⑤'s
`setupLookaside`) reads exactly, ⑤'s block is the ⑥ emulator block line for line on the shared core
(pager heap, cache hits, schema heap, largest pcache), and the run repeats sw80a to 0.05 %. So
**⑤-O2 / native-O2 = 1.3624 here (1.3627 in sw80a) is a lookaside-on against lookaside-on pair, and
⑥(arm C)/⑤ = 1.1791 is on-against-on** — the exposure carried since 02:30 is closed for both. The -O0
half of the account (⑤-O0 with `--stats`, predicted ON as well) is the next boot.
Labelling, so that a ratio's two operands never come from different boots unsaid: the on-against-on
demonstration attaches to THIS boot's ⑤ reading, so the matched-configuration figure is **⑥(arm C) /
⑤(sw8x-b80s-O2) = 1,376,190,813 / 1,166,594,074 = 1.1797** (compound against this boot's native
856,305,453: 1.6071); 1.1791 is the same ratio against sw80a's ⑤, whose lookaside state is inferred
by the same mechanism with this boot as the evidence — immaterial in magnitude, and both are named.
Reproducibility, worth its own sentence: ⑤-O2 repeats across boots to −0.045 % and native -O2 to
−0.017 %, controls either side — the tightest statement this corpus has made about board stability,
and a bound (not a refutation) on how much the TIMING caveat's "wrong intermittently and
data-dependently" can perturb these particular figures.

**Boot sw8x-b80s-O0 (03:12–03:23): ⑤-O0's lookaside is ON too — the -O0 side of the account read
directly.** Cell ⑤ at -O0 (`e6ee5255c896aa21`, the sw75 image) with `--stats`: controls 4 and 4, one
banner, `112006 38bb59fd`, **Successful lookasides 25,010, Slots Used 1 (max 154), size faults 157, OOM 0**,
pager heap 315,200, cache hits 31,797, schema heap 16,448, largest pcache 4,592 — the same block as ⑤-O2
and as the ⑥ emulator, line for line — and **`SPEEDTEST1-CYCLES 2552179361`** (+0.027 % on sw75's
2,551,483,818, CPI 3.761); native -O2 in the same boot 856,676,117 warm (+0.026 % on sw80a), 25,122 hits.
So the stock `setupLookaside` keeps its lookaside at both optimisation levels on silicon, as the
source and the scan said it would, and the -O0 pair (sw79, 1.1024) rests on a read configuration
on both sides: ⑥-O0's counters are the emulator's, ⑤-O0's lookaside is on. The whole exposure named
at 02:30 is closed: every ratio on record now has both operands' lookaside state READ, not inferred.

**Precision of the ⑥/⑤/native family across boots (tonight's repeats, controls either side of every arm):**

| image | boots | spread | half-range |
|---|---|---|---|
| native -O2 `b36eb3814c3cefce` (sw80a, sw8x-b80s-O2, sw8x-b80s-O0) | 3 | 0.043 % | 0.022 % |
| ⑤ -O2 `d61c8bf784f2bbd1` (sw80a, sw8x-b80s-O2) | 2 | 0.045 % | 0.022 % |
| ⑤ -O0 `e6ee5255c896aa21` (sw75, sw8x-b80s-O0) | 2 | 0.027 % | 0.014 % |
| ⑥ -O2 `c506694f9f6f6889`, the lookaside-off run repeated (sw80b, sw81) | 2 | 0.034 % | 0.017 % |

This is the measured precision of the whole family, not an anecdote about one pair, and it is the
answer to the fair question the TIMING caveat above invites — a design that does not meet timing is
wrong intermittently and data-dependently, so how much do these numbers move? Under half a tenth of a
percent across boots for this workload, with the controls passing. It bounds the caveat rather than
refuting it, and the ratios it underlies (1.3624, 1.1797, 1.607, 1.1024) rest on differences three
orders of magnitude larger than the spread.

### §7u — E5 of the Sublet-paper plan: M3's memory ledger for P1's size-1 arms (desk work from the images, the loader, the RTL and two census runs, 2026-09-15 01:30)

**Inputs.** The allocation census (`SPEEDTEST1_ALLOCSTATS=1`, a diagnostic build that perturbs timing and
is never a cycle row) on the emulator: cell ⑤ (memsys5 + lookaside `1200,40`, 2 MiB static heap; census
image `9de2fc4e0db934ee` at -O1 because the -O0 image has 552 bytes of headroom under the order-10 ceiling
and the census does not fit) reads `CARVED 6235136 PEAK 1349056 ALLOCS 7560`, `Successful lookasides
25010`, `Lookaside Slots Used 1 (max 154)`, `Lookaside size faults 157`, `Largest Pcache Allocation 4592`,
`Pcache Overflow Bytes max 995328`; cell ⑥ (Sublet, census image `649ccb58f7ff8508`, the 1,419,584 pool)
(at -O0, the measure script's default; the two arms' census images therefore differ in optimisation level,
and `ALLOCS` equal at 7,560 says the census does not) reads `CARVED 6177792 PEAK 1291712 ALLOCS 7560` with
the same lookaside and pcache figures. `CARVED` and `PEAK` both differ by exactly 57,344 bytes between the
arms — one constant offset in two independently counted quantities, which is what the removal of memsys5's
in-heap control array from the Sublet pool looks like, and evidence the census counts what it says. `ALLOCS`
(memsys5 allocations after lookaside) is 7,560 on both arms and the emulator's `delin` is 32,565 at both
pool sizes, so the census is pool-independent: the workload asks for the same objects whatever the
geometry. `CARVED` is every byte ever handed out (what a never-coalescing allocator would need);
`PEAK` the largest live payload. Image sizes are `llvm-size` of the measured images; the loader's
`Domain requirement` lines are the P1 boots' own; the node and tag figures are the RTL lane's
(2026-09-14: 16 bytes per node, 65,536 entries, one shadow byte per 16-byte granule, a 2,048-bit
on-chip array); the tables formula is the port's (`speedtest1_measure.c:105-119`).

| category | cell ② native (lookaside ON) | cell ⑤ memsys5 + lookaside, 2 MiB static | cell ⑥ Sublet, 2 MiB pool |
|---|---|---|---|
| payload, occupied (peak live) | ≈ the same workload: 7,560 allocations, `PEAK` ≈ 1.3 MB (native has no census build; its lookaside 25,122 hits) | **1,349,056** (`PEAK`, memsys5 rounding included) | **1,291,712** (`PEAK`) |
| payload, reserved | 2 MiB static heap (in `.bss`: 2,168,144 with the rest) | **2,097,152** static heap (`SPEEDTEST1_HEAP`, in `.bss` → dom_data) | **2,097,152** pool region (`--arena 2097152`; the §4g row used 1,421,312) |
| allocator control inside the payload region | memsys5's own: 1 byte per 64-byte atom + link heads | **≈ 32,768 + links** (`aCtrl` 1 B/atom, `Mem5Link` per free block), inside the 2 MiB | none: the pool is payload only |
| side metadata (tables beside the pool) | — | — | **1,344,064** reserved (`--tables`): `aCtrl` 32,768 + `aLink` 262,144 + `aCap` 524,288 (one capability per atom) + `aPar` 524,800 (the split-block handles) + 64; occupied part not instrumented |
| lookaside pool (inside the payload region) | 48,000 (1,200 × 40) | 48,000 | 48,000 |
| revocation-node metadata (RTL, platform) | — | — | **693,680 occupied** by the run (43,355 nodes × 16 B, never reclaimed) of **1,048,576 reserved** (65,536 × 16 B) |
| tag storage | — | — (no capabilities minted for payload) | **131,072** shadow bytes for the 2 MiB pool + **84,004** for the tables (1 B per 16-B granule, 6.25 %); platform: 60.18 MiB shadow reserved for 1 GiB, 256 B on chip |
| runtime: domain stack, glue, hostcall regions | process stack (Linux) | stack **385,024** (declared), hostcall 2 × 65,536 (readback host) | stack **1,048,576** (the measured image's declaration), hostcall 2 × 65,536 |
| code + rodata / data / bss | 806,036 / 7,952 / 2,168,144 | 1,463,600 / 15,616 / 2,103,072 | 1,468,548 / 15,616 / 6,160 |
| loader `Domain requirement` (dom_data) | — | 2,701,904 (= heap 2,097,152 + stack 385,024 + globals) | 1,268,832 (stack 1,048,576 + globals; the pool and tables are regions) |

**Reading.** Occupied payload is the same to within memsys5's rounding on both capability arms (7,560
allocations, ≈ 1.3 MB peak) and both reserve 2 MiB for it; what Sublet ADDS is entirely outside the
payload region, and it is larger than the payload it protects: **the discipline's metadata for this
run is 2,252,820 bytes against a peak live payload of 1,291,712 — 1.74×** (tables 1,344,064 + the
run's node-table consumption 693,680 + tag shadow 215,076). The three parts, as ratios, since each is
geometry-independent by construction: the tables are **41 bytes per 64-byte atom = 64.09 % of the
backing pool** at any pool size (the design's cost model; the earlier misreading of this figure as "the
heap" is retracted in §7s); the node table is **monotone consumption, not a peak** — 693,680 of
1,048,576 bytes = 66.2 % spent by one size-1 run and never returned, the M1 dependency expressed in
bytes (a second run in the boot exhausts it, R-12), so it is reserved-that-never-returns rather than an
occupancy; the tag shadow is 6.25 % of every byte a capability can address. What Sublet REMOVES is
memsys5's control array from inside the heap (the 57,344-byte offset above). Reserved-vs-occupied is
kept apart in every row; the tables' occupied fraction and the tag array's occupied lines are not
instrumented and are reported as reserved. Cell ⑥'s census at the 2 MiB pool (the same census image through the readback host at
`--arena 2097152`, 01:39) reads `CARVED 6177792 PEAK 1291712 ALLOCS 7560` — identical to the
1,419,584-pool figures to the byte, as `ALLOCS` and `delin` said it would be.

### §7t — E3 of the Sublet-paper plan: R1's release-to-reuse cost on silicon, boot 1 of 8 (2026-09-15 01:20–01:37)

**What ran.** The R1 slots-and-pools harness (`capstone/sublet/r1/r1_slots_pools.c`, image
`6a569a7e5e34178b`, -O1, entry 0x410000) through the readback host `2c9e82d101b48160` on the SQLite
host's `--speedtest1` protocol: one invocation = one fresh domain and one fresh `--arena` grant (4 MiB;
8 MiB for the unrelated-heap series, 2 MiB for object-free) with a 64 KiB `--tables` region above it
(M-9), one repetition of one (arm, series, pattern) per invocation, twelve invocations per boot from a
90-line repetition-major list (5 repetitions × 18), controls first and last. Boot 1 = repetition 1 of the
spatial arm's nine invocations and the Sublet arm's affected-nodes shared/combined and released-bytes
shared. Bitstream `caplifive_r30r31_1bfff7776`, monitor `4274268`, module `d04bd83`. Pre-registered in
the driver header: retval 4 twice; twelve `speedtest1-ran=0x4EB1xxxx`; twelve `released pool rc=1`;
every point `ok=1 bad=0`; `nd = 2n` on shared nodes points; `fb = B` and type 3 (UNINIT) on
shared/combined; the fill ~1.5 cycles/byte (24 per 16-byte `stc`, the July fillcost figure); REVOKE
flat in n if the RTL's revoke is O(1), "a rise with n is the node-linear finding R1 asks about".

Read: controls 4 and 4; twelve ran codes, all distinct for the Sublet arm (the low 16 bits are the
nodes minted); twelve releases `rc=1`; 57 point lines, all `ok=1 bad=0` (the driver's own summary
counted one `bad≠0` because a monitor share marker spliced that line mid-token; the bundle generator
deletes markers before reassembly and reads 57/57 clean, every invocation's line count equal to the
harness's own `lines=` declaration); no HARD STOP, no entry stall, no fault, no `create_region`
failure; the boot banner is chunk-split in the run-scoped transcript (as in sw78 r1b4) and the
fresh-run evidence is the twelve new ran codes after this run's `load_image`. Exclusive cycles
(mcycle in the domain), the Sublet arm, repetition 1:

| series | pattern | n | B | nd | bookkeeping | REVOKE | fill | INIT | reissue | total | fill bytes | type |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| nodes | shared | 1 | 256 KiB | 2 | 475 | 76 | 474,921 | 6 | 925 | 476,403 | 262,144 | 3 |
| nodes | shared | 4 | 256 KiB | 8 | 358 | 213 | 474,817 | 5 | 800 | 476,193 | 262,144 | 3 |
| nodes | shared | 16 | 256 KiB | 32 | 996 | 748 | 474,817 | 5 | 814 | 477,380 | 262,144 | 3 |
| nodes | shared | 64 | 256 KiB | 128 | 3,693 | 2,931 | 474,817 | 5 | 901 | 482,347 | 262,144 | 3 |
| nodes | shared | 256 | 256 KiB | 512 | 15,072 | 11,634 | 474,817 | 5 | 797 | 502,325 | 262,144 | 3 |
| nodes | combined | 1 | 256 KiB | 2 | 379 | 55 | 474,921 | 6 | 875 | 476,236 | 262,144 | 3 |
| nodes | combined | 4 | 256 KiB | 8 | 512 | 133 | 474,884 | 6 | 711 | 476,246 | 262,144 | 3 |
| nodes | combined | 16 | 256 KiB | 32 | 1,068 | 636 | 474,817 | 5 | 773 | 477,299 | 262,144 | 3 |
| nodes | combined | 64 | 256 KiB | 128 | 3,723 | 2,348 | 474,817 | 5 | 738 | 481,631 | 262,144 | 3 |
| nodes | combined | 256 | 256 KiB | 512 | 14,964 | 9,005 | 474,817 | 5 | 986 | 499,777 | 262,144 | 3 |
| bytes | shared | 16 | 4 KiB | 32 | 1,274 | 724 | 7,208 | 6 | 993 | 10,205 | 4,096 | 3 |
| bytes | shared | 16 | 16 KiB | 32 | 914 | 818 | 29,377 | 5 | 789 | 31,903 | 16,384 | 3 |
| bytes | shared | 16 | 64 KiB | 32 | 915 | 817 | 118,465 | 5 | 785 | 120,987 | 65,536 | 3 |
| bytes | shared | 16 | 256 KiB | 32 | 915 | 816 | 474,817 | 5 | 785 | 477,338 | 262,144 | 3 |
| bytes | shared | 16 | 1 MiB | 32 | 915 | 822 | 1,900,225 | 5 | 785 | 1,902,752 | 1,048,576 | 3 |

The exclusive brackets sum to the outer bracket with zero residual on every row (the instrument
accounts for the whole measurement, which is what makes the decomposition citable). The spatial arm's
rows (the same fixtures as plain pointers into one alias; bookkeeping and reissue only) read
bookkeeping 301 / 199 / 431 / 1,649 / 7,217 and reissue 348 / 169 / 285 / 462 / 486 cycles for n = 1
… 256 (shared); they are in the bundle.

**Readings (N = 1; repetitions 2–5 follow in boots 2–8).**

* **REVOKE is node-linear on the RTL.** Against the pre-registered "flat if O(1)": 76 → 213 → 748 →
  2,931 → 11,634 cycles for 2 → 512 nodes under the handle, (11,634 − 76) / (512 − 2) = **22.7 cycles per
  revocation node** the withdrawal kills; the emulator counts 2 instructions for it at every n. The
  combined pattern (every even leaf freed and reissued before the withdrawal) reads 9,005 at n = 256 =
  17.6 per minted node, i.e. the walk is over the LIVE descendants (the freed leaves' handle nodes were
  already dead). R1's "report node-linear work if observed": observed.
* **The fill the UNINIT rule forces is byte-linear at 1.76–1.81 cycles/byte** — 28.2 / 28.7 / 28.9 /
  29.0 / 29.0 cycles per 16-byte `stc` at B = 4 KiB … 1 MiB — and does NOT bend with B: the slope is the
  same below and above the 32 KiB data cache — a 2.8 % spread between fully cache-resident and far
  past it, where a cache-latency-bound fill would show far more — so the fill is bound by the store
  path's bandwidth, not by cache latency: capability-grained stores retire through the write-through,
  no-write-allocate cache regardless of residency, and the small rise from 4 KiB is loop overhead
  amortising, not a cache knee (do not read 1.76 as the start of a curve). That also scopes the claim:
  1.81 c/B is a property of THIS memory system's store path and transfers to another implementation
  only as far as its store bandwidth does. Pre-registered 1.5 c/B from the July fillcost rung's 23.6
  cycles per store; the harness's loop is five instructions per store (CPI ≈ 5.8 on the fill).
* **The terms are separable, so the release cost is a sum, not a fit.** REVOKE is flat in B at fixed
  n (724–822 cycles at n = 16 for every B; the nodes-series slope predicts 22.66 × 32 = 725 at the low
  end exactly) and the fill is flat in n at fixed B (474,817 at every n for B = 256 KiB); each term
  depends only on its own variable, which licenses writing, for this RTL and store path,
  **release ≈ 1.81·B + 22.7·nd + 58.9·n + O(1)** (bytes filled, nodes killed, leaves cleared) — a model a
  reader can apply to their own geometry, where a grid fit could not be, and the thing to put where
  the manuscript's constant-time claim stands.
  The fill is 94.5 % (n = 256) to 99.5 % (n = 1) of the release at B = 256 KiB and 99.9 % at 1 MiB; the
  node-linear REVOKE overtakes it only past nd ≈ 20,900 nodes at B = 256 KiB (B-conditional).
* **INIT itself costs 5–6 cycles as bracketed, 3–6 net of the timer's 2-cycle floor (§7v)** — 0.001 % of the release. The expensive thing is the write-through
  the specification's UNINIT rule requires before INIT succeeds, not the instruction: a rule, and so
  addressable by design (an INIT that accepts a region without the capability-grained walk, or a bulk
  clear), which the number argues for — 474,817 cycles per 256 KiB release to establish a property.
* Bookkeeping is ~58 cycles per leaf (a capability-slot clear plus a pointer null; the `stc` itself is
  ~29), reissue (a take, a checked store and load in the returned region) ~800–1,000.
* For the manuscript's two formulations of the release cost (the intro's "time independent of the
  objects inside it", the motivation's O(children)): the first is refuted outright — three terms
  scale, none is flat; the second is consistent with REVOKE and bookkeeping; but the term that
  dominates, the byte-linear fill, is one the paper does not model — the sharper statement is "95–99 %
  of measured release time is a dimension the paper's cost argument does not discuss", not "R3 is
  wrong". The lead's framing call, as with tab:safety.
* The n = 1 fill (474,921) is 104 cycles above the others' 474,817 (0.02 %); noted, to be read against
  repetitions 2–5.

**Harness findings on the way to this boot** (registry M-9, M-10): a pool released while
top-of-stack is popped and the next `create_region` in the boot faults inside the monitor — hence the
`--tables` region above every arena; the region slots are never reclaimed within a boot, ~14
region-bearing invocations before `create_region` fails — hence twelve per boot; the emulator console
truncates a long guest command silently — hence the invocation list in a script.

**Boot 2 of 8 (01:52–02:09): the unrelated-heap, depth and object series under Sublet, and the spatial
arm's second repetition.** Invocation lines 13–24 (Sublet bytes/combined, heap shared + combined, depth
shared + combined, object shared; spatial nodes/bytes/heap shared + combined, repetition 2), the same
image `6a569a7e5e34178b`, controls 4 and 4, 57 point lines and 12 end lines, no refused line, no bad
column, no `create_region` failure; the bundle regenerated over both boots holds 114 records with no
warning.

* **The release cost does not depend on the unrelated heap.** With n = 16, B = 256 KiB and U = 64 KiB,
  256 KiB, 1 MiB, 4 MiB of live, unrelated regions beside the released one: 477,207 / 477,200 /
  477,198 / 477,203 cycles (combined), 477,377 / 477,353 / 477,353 / 477,355 (shared) — flat to
  0.005 % across a 64× range of heap. The walk is over the handle's descendants, not the heap. The
  U = 0 point reads 477,744 / 477,872, ~550 higher, and it is the first point of its invocation: its
  bookkeeping and reissue carry the cold cost (bk 1,242 vs 1,095, re 1,018 vs 731; the fill also +106,
  as boot 1's n = 1 point was) — a warm-up, not a heap effect, and the reason every series here is read
  from its second point on.
* **Depth does not change the cost at a fixed set of affected nodes.** Nesting depth 1 / 2 / 4 / 8 with
  the same n = 16, B = 256 KiB: nd = 47 at every depth, REVOKE 852 / 815 / 812 / 845 (combined) and
  958 / 1,004 / 1,021 / 1,003 (shared), totals 478,340 / 478,011 / 477,986 / 477,989 and 478,658 /
  478,130 / 478,082 / 478,067 — within 0.1 %, the depth-1 point again first in its invocation (and the
  only one whose INIT reads 62 cycles instead of 5: cold). The revocation walk is priced per node it
  kills, not per level it crosses.
* **A single object's release-to-reuse under Sublet is 578–658 cycles at 64 B–4 KiB** (bookkeeping
  166–224, REVOKE 45–62, fill 7–12, INIT 2, reissue 347–375) against the spatial arm's 192–215 — the
  discipline adds ~390–440 cycles per object, almost all of it the reissue's take and checked access,
  and the byte-linear fill is ABSENT: an object goes out as a non-linear alias, so its revoke hands the
  region back initialised (fill bytes 0, the 7–12 cycles are the loop's test), exactly the behaviour
  the SQLite counters show (`init` climbs with merges, not with frees). The 16 B point (1,013 vs 527)
  is first-in-invocation. So the cost the paper's object-free series wants is a few hundred cycles,
  and the fill that dominates the region series does not enter it.
* The Sublet bytes series in the combined pattern: 9,851 / 31,784 / 120,868 / 477,248 / 1,902,631
  cycles for 4 KiB … 1 MiB, its fill 7,221 / 29,402 / 118,490 / 474,827 / 1,900,250 — the shared
  pattern's fill to within 25 cycles at every B, so the combined pattern's freed-and-reissued leaves
  change bookkeeping (1,017–1,202 vs 914–1,274) and nothing else.
* **The spatial arm repeats to the cycle.** Repetition 2's medians equal repetition 1's at every point
  that is not first in its invocation (nodes/shared bookkeeping 303 / 215 / 431 / 1,665 / 7,217, reissue
  347 / 169 / 285 / 460 / 486; the bytes and heap points 704–759 in total), so the board's per-point
  noise is a few cycles and the repetitions the protocol asks for are a check on the RTL's
  determinism, not on a distribution.

**Boot 3 of 8 (02:27–02:45): repetition 2 of every Sublet series and of the spatial depth/object series.**
Lines 25–36, controls 4 and 4, 54 point lines, 12 end lines, no refused line; the bundle over three boots
holds 168 records with no warning. The Sublet arm repeats like the spatial one: at every point the
second repetition's REVOKE, bookkeeping and reissue are within a few cycles of the first (nodes/shared
REVOKE medians over two repetitions 76 / 209 / 782 / 2,942 / 11,833 for n = 1 … 256; the fill 474,817 at
every B = 256 KiB point of both repetitions, 1,900,225 at 1 MiB), so the RTL's release cost is
deterministic to the cycle and the protocol's five repetitions will not widen an interval, only
confirm one. Boots 4–8 (repetitions 3–5) follow the two ⑤ `--stats` boots and arm C (§7s).

**Boots 4–8 and the rerun of 5 (03:25–04:58): E3 complete — 420 records over eight boots, 84 cases at
five repetitions each, no warning.** Every boot: controls 4 and 4, every point line `ok=1 bad=0`, no
refused line, no `create_region` failure (boot 5's first launch was refused by the preflight's control
check, §7s, and rerun last). Medians over five repetitions, `custom-sublet`, shared pattern, B = 256 KiB
unless stated:

| series | points | REVOKE | fill | bookkeeping | reissue | total |
|---|---|---|---|---|---|---|
| nodes n = 1 / 4 / 16 / 64 / 256 (nd = 2n) | 5 | 102 / 201 / 817 / 2,931 / 11,811 | 474,921 / 474,817 ×4 | 455 / 360 / 919 / 3,628 / 14,972 | 925 / 785 / 792 / 877 / 916 | 476,417 … 502,406 |
| bytes B = 4 K / 16 K / 64 K / 256 K / 1 M | 5 | 697 / 796 / 794 / 799 / 794 | 7,209 / 29,377 / 118,465 / 474,817 / 1,900,225 | 1,276 / 915 ×4 | 925 / 793 ×4 | 10,119 / 31,903 / 120,975 / 477,329 / 1,902,732 |
| heap U = 0 / 64 K / 256 K / 1 M / 4 M | 5 | 701 / 790 / 808 / 804 / 807 | 474,921 / 474,817 / 474,812 ×3 | 1,291 / 948 / 931 ×3 | 960 / 800 / 792 / 793 / 797 | 477,874 / 477,366 / 477,350 / 477,353 / 477,353 |
| depth c = 1 / 2 / 4 / 8 (nd = 47) | 4 | 958 / 993 / 994 / 994 | 474,812 ×4 | 1,779 / 1,515 / 1,452 / 1,455 | 1,026 / 800 / 793 / 800 | 478,634 / 478,130 / 478,082 / 478,067 |
| object S = 16 / 64 / 256 / 4096 B | 4 | 45 / 51 / 62 / 45 | 7 / 12 ×3 | 308 / 166 / 189 / 185 | 651 / 355 / 347 / 347 | 1,013 / 593 / 612 / 608 |

The slopes the manuscript's figure wants, from the five-repetition medians: **REVOKE 23.0 cycles per
revocation node** ((11,811 − 102) / 510; the combined pattern 8,985 at n = 256 = 17.6 per minted node,
the walk being over live descendants); **the fill 1.81 cycles per byte** at every B from 4 KiB to 1 MiB
(28.2–29.0 per 16-byte `stc`); heap and depth flat within 0.02 % from the second point of each series;
the first point of every invocation carries a few hundred cycles of cold bookkeeping and reissue and
is not a series effect. The spatial arm (`custom-spatial`) at the same points: 368–1,066 cycles in
total everywhere except the node series (7,681 at n = 256, its bookkeeping), and it repeats to the
cycle. **Bundle:** `experiments/results/R1/fpga-2026-09-15/` in the paper repository's record shape
(manifest, points.csv, runs.jsonl, raw transcripts per boot, summary), on the local board branch beside
the E1 bundle; capacity-bounded and labelled so (node identifiers not recycled).

**What the completed series say about the manuscript's release-cost claims — a correction of the
boot-1 reading, from the paper lane's re-read of the object series.** Boot 1's bullet said the intro's
formulation is refuted outright and the motivation's `O(children)` is consistent; the five-repetition
object series sharpens that into three statements, and one of them is a confirmation the earlier
wording did not give the paper: (i) **`O(1)` per object — CONFIRMED**: 593 / 612 / 608 cycles at 64 /
256 / 4096 B, a 64× size range moving the cost 2.5 %, with no fill because revoking an alias returns
the region already initialised. (ii) **`O(children)` per block — incomplete rather than wrong**: REVOKE
(23.0 cycles per node) and bookkeeping (58.9 per leaf) ARE `O(children)`; what the paper does not model
is the byte-linear fill that dominates them. (iii) **"time independent of the objects inside it" —
refuted**: three terms scale. Two of the flat series are positive findings about the design, not
controls: **release is bounded by the subtree, not by the pool** — 477,350 to 477,366 cycles across
64 KiB to 4 MiB of unrelated live regions, a 0.0034 % spread over a 64× range — and **a node's cost does
not depend on where it sits in the tree** — 478,067 to 478,130 across depth 1 to 8 at fixed nd,
0.013 %. Those are the two objections a reviewer raises against any revocation scheme ("does it scan
the world?", "does nesting cost more?"), answered with flat lines over wide ranges. And because the
machine repeats to a few cycles, the medians ARE the values: the five repetitions establish
determinism, and no confidence interval is implied or needed.

### §7v — E4 of the Sublet-paper plan: H1's calibration on silicon — the timer's cost and the memory latency (boot sw8x-e4, 2026-09-15 11:24–11:36)

**What ran.** The R1 harness with one added series (`--series latency`, `capstone/sublet/r1/`: a
dependent-load chase over a B-byte region taken as one plain alias, every 64-byte line holding the index
of the next in a single random cycle built by Sattolo's shuffle inside the region, one warming
traversal then the timed ones, 65,536 plain 8-byte loads per traversal — the figure `tab:hardware` asks
for and M2's calibration, not a capability-load figure), image `3d6c24a64bceef00` at 0x410000, emulator
passes on record (the chase shows the loop's five instructions per load at every size, the flat shape
an emulator gives). Boot: control 4 → the chase at 4 KiB, 16 KiB, 64 KiB, 256 KiB, 1 MiB, three timed
traversals each → `--calib` three times (fresh domain each) → one nodes/shared Sublet invocation as the
regression of the unchanged code → control 4; five `speedtest1-ran`, no refusal, one banner.

| working set | lines | cycles per dependent load (three traversals) |
|---|---|---|
| 4 KiB | 64 | **9.00 / 9.00 / 9.00** |
| 16 KiB | 256 | **9.00 / 9.00 / 9.00** |
| 64 KiB | 1,024 | 40.81 / 40.78 / 40.76 |
| 256 KiB | 4,096 | 48.16 / 48.14 / 48.12 |
| 1 MiB | 16,384 | **48.17 / 48.17 / 48.17** |

**Readings.** (1) **A dependent load costs 9.00 cycles when the working set sits in the 32 KiB data
cache and 48.2 cycles when it does not** — flat from 256 KiB to 1 MiB, so 48.2 is the DRAM-resident
figure for this core and memory system (the loop's own five instructions are inside both numbers;
the difference, 39 cycles, is the miss cost), and 64 KiB reads 40.8 as the partial-residency point
between them. Deterministic to 0.05 cycles across three traversals; the emulator has no such
structure. **This is the positive control E3's fill reading needed:** on the same memory system and
boot family, a dependent load is 5.36× residency-sensitive (9.00 → 48.2) while the fill is 1.03×
(1.760 → 1.812 cycles per byte from 4 KiB to 1 MiB) — loads are 5.2× more sensitive to residency than
the fill is. §7t's "store-path bound, not cache-latency bound" was an inference from an absent
effect; E4 shows the effect exists on this hardware and the fill does not see it, which turns "it did
not bend" into "it cannot bend, and here is what it is immune to". (2) **The timer costs 2 cycles**: back-to-back `csrr mcycle` reads differ by 2, three
domains out of three (the emulator says 1), and back-to-back `minstret` reads by 1 — so every
bracket in §7t is inflated by 2 cycles, which is 0.0004 % of a 474,817-cycle fill and 2 % of a
102-cycle REVOKE (the n = 1 point) and 33–40 % of the INIT bracket, the smallest in the table — so INIT's
absolute value is **3–6 cycles** with the floor stated, wherever it is quoted; the brackets are reported
raw and no conclusion moves (INIT is negligible against the fill at 3 as at 6). (3) The
regression invocation reads the unchanged code unchanged: nd = 2n, the fill 474,817 at every point,
REVOKE 126 / 182 / 731 / 2,838 / 11,714 for n = 1 … 256 (a single cold repetition, within the
five-repetition medians' first-point spread). **What E4 does not deliver:** a directed hardware test of
the forbidden linear copy (simulation coverage only, marked pending in the manifest), and the
synth lane's per-module area extraction; the exhaustion diagnostic is sw74b's (§7q) and the
instruction families are exercised by the S1S2 and R1 cells (the manifest lists which, with
repetitions). Manifest: `experiments/results/H1/fpga-2026-09-15/manifest.json` on the local board
branch, calibration and instruction tests filled.

### §7w — F4 of the follow-on plan: does the deployed RTL clear a LINEAR source? R-21 and R-22 read on silicon (boot sw8x-f4, 2026-09-15 12:43–12:53)

**What ran.** The R1 harness's `--series linear` (image `55e6a187d52e5cc8` at 0x410000): eight arms in the
simulation repro's order (`linear-clear-audit.S`), each a type read of the operand AFTER the operation
(7 = not a capability, i.e. cleared; 0 = LINEAR; 1 = NONLIN), none able to fault, on fresh 4 KiB linear
carves from the arena; three repetitions in each of two fresh domains, then a nodes regression, between
two controls (4 and 4; one banner). Pre-registered from the registry's OPEN statuses: arm 0 (`movc` of a
LINEAR source, the instrument control) 7; arm 1 (`cincoffset` of a NONLIN source, the conformance
control) 1; arm 2 (`cincoffset`, LINEAR) **0 per R-21**; arm 3 (`scc`, LINEAR) **0 per R-21**; arm 4 (the
slot after `ldc` of a LINEAR capability) read; arm 5 (its NONLIN control) 1; arm 6 (the register after
`stc` of a LINEAR capability) **0 per R-22**; arm 7 (its NONLIN control) 1.

| arm | operation | operand before | on silicon (6 readings) | emulator | spec |
|---|---|---|---|---|---|
| 0 | `movc t1, t0`, LINEAR (instrument control) | 0 | **7** | 7 | 7 |
| 1 | `cincoffset t1, t0, 64`, NONLIN (conformance control) | 1 | **1** | 1 | 1 |
| 2 | `cincoffset t1, t0, 64`, LINEAR | 0 | **7** | 7 | 7 |
| 3 | `scc t1, t0, 64`, LINEAR | 0 | **7** | 7 | 7 |
| 4 | the slot after `ldc t0` of a LINEAR capability | 0 | **7** | **0** | 7 |
| 5 | the slot after `ldc` of a NONLIN capability (control) | 1 | **1** | 1 | 1 |
| 6 | the register after `stc t0` of a LINEAR capability | 0 | **7** | **0** | 7 |
| 7 | the register after `stc` of a NONLIN capability (control) | 1 | **1** | 1 | 1 |

**Reading.** The instrument can see a clear (arm 0) and does not clear unconditionally (arms 1, 5, 7),
and every probe reads the SPECIFICATION on the deployed bitstream: **the linear source is cleared by
`cincoffset` and by `scc`, a linear capability is moved out of its slot by `ldc`, and the register is
nulled by `stc`** — identical in six readings each. So the pre-registration is refuted where it followed
the registry: R-21 is not present on `caplifive_r30r31_1bfff7776` for `cincoffset` (its 2026-09-05 sweep
note had already recorded that half gone at 5097eb166) nor for `scc` (not in that note), and **R-22 is not
present at all** — the entry's source analysis describes an earlier revision, and which change fixed it
is not read here (the RTL lane's to confirm from source). The scope, claim by claim, since R-21 makes five: `cincoffset` and `scc` measured conformant here;
`tighten` and `shrinkto` not probed on this bitstream. **They were probed later, on
`caplifive_r42_6cbdaeeb4.bit` (2026-09-25, boot r42e3b, image `cbf8cb41eb56c477`), and both COPY:** arm 8
(`tighten`, LINEAR) and arm 10 (`shrinkto`, LINEAR) read 0, so the linear source survives the operation
and R-21 is PRESENT on R-42 for those two. Their NONLIN controls (arms 9, 11) read 1, and on the same boot
arms 2, 3, 4 and 6 (`cincoffset`, `scc`, `ldc`, `stc`) read 7 again, as in the table above. (The first
boot, r42e3, trapped cause 29 at the `tighten` because the harness encoded permission immediate 12, which
is Q-13, not the linear source.) Result lines: `r42-e3-linear.result-lines.txt`; registry: R-21. `init`'s DUPLICATION —
the worst of the five, a second live copy rather than a missing clear — was not re-probed here because it
is R-25, fixed and confirmed on silicon 2026-09-09 (boot sw41 returned through the consumed-source store on
the r25r26r27 bitstream, an ancestor of the deployed one). **Origin (the RTL lane, from the history):** one
commit, `b047f32eb` (2026-08-12, "Fixed some linearity enforcement issue"), an ancestor of `1bfff7776`, added
the STC writebacks that are R-22's clear (both the UNINIT and the non-UNINIT path) and the three cnull
writebacks on the CINCOFFSET paths that are R-21's `cincoffset`/`cincoffsetimm`/`scc` half, and shipped the
directed tests now in the suite (`cincoffset-linear-clear.S`, `scc-linear-clear.S`, `stc-register-clear.S`,
…); the `ldc` slot clear read here is NOT attributable to it on that evidence and stays unidentified. The
registry's source tables for R-21/R-22 were a month behind the deployed RTL — read at the entries' filing
and never re-read after the fix landed — which is why the pre-registration followed them and lost. There is
nothing to hand to the hardware side, so the two repro folders the plan foresaw are not written.
**The divergent side is the emulator:** on the same image it clears `movc`/`cincoffset`/`scc` sources
but neither empties the slot on `ldc` (arm 4 reads 0) nor nulls the register on `stc` (arm 6 reads 0) —
`trans_csldc`/`trans_csstc` write no `cnull`, as R-21's text noted — registered as Q-12. A port that
relies on a linear capability surviving in memory after a load, or in a register after a store, passes on
the emulator and loses it on silicon; `sublet.h`'s primitives were written for the silicon behaviour
(every reader stores back), which is why the Sublet port's counters agree between the two machines.
The regression invocation reads unchanged (nd = 2n; REVOKE 96 / 190 / 885 / 3,014 / 11,741 for
n = 1 … 256, a single cold repetition). H1's forbidden-linear-copy family is therefore MEASURED on
hardware, as a passing test for the instructions exercised.

### §7x — The M-mode arm of the LSU gate question, answered at the desk: R-34 (RTL simulation, 2026-09-15 13:40–13:55)

**Headline: a stock RISC-V compliance test fails on this core.** `rv64mi-p-ma_addr`, with no Capstone instruction and
capmode never set, returns wrong data without a trap for the `ld` that crosses an 8-byte word: the LSU raises its
exceptions and the load unit drops them (R-34). The capability clauses ride on the same path. The measurements are
not contaminated by it: the computed results match a machine WITHOUT the defect (the `112006 38bb59fd` speedtest1 hash
under capstone-qemu, **§4g.1**, and the 10,807-record SQLLogicTest corpus identical to native x86, §7c — arm-vs-arm
agreement on the same core would not have shown it), and the cycle and counter values are CSR reads, not loads through
the LSU path (the argument is in the R-34 folder). It is a base-core defect, not an extension's.

*(Two corrections, 2026-09-15, paper lane. **The citation was wrong:** this sentence cited §7c for the speedtest1
hash, and §7c is the SQLLogicTest corpus — it contains no occurrence of `112006 38bb59fd`, `speedtest1` or
`38bb59fd` anywhere. The hash is in §4g.1 (`:1054`). §7c remains the right cite for the corpus half, and both
are now named. **And the scope of "not contaminated" needs saying out loud:** that oracle compares computed
RESULTS against machines that do not model a CVA6 LSU, so it covers every number whose reading is a value. It
cannot cover a measurement whose reading is *"no trap occurred"* — which is exactly the four plain-data-access
rows of the safety matrix, conceded two paragraphs below. As written the sentence sits in the headline paragraph
and reads as covering all of §7; it does not, and the exception is not a small one.)*

The paper lane's request after E1 — run the `obn` probe from M-mode with capmode set, to separate "the
plain-access checker is unreachable from a domain" from "the checker is broken" — was answered without a
boot. Two desk facts first: cause 24 is this core's `DEBUG_REQUEST` (R-24), so a live untagged-base clause
halts rather than traps and the pre-registered "traps, cause 24" was unmeasurable; and the monitor's own
rdtime emulation stores through an untagged base in M-mode at every Linux clock read without halting. The
arm then ran as a directed RTL test (`tests/fpga-repros/R34-lsu-exception-lost-on-immediate-grant/`): with
both gate inputs witnessed and the block demonstrably running, a load through a write-only capability, a load
at `bound_end`, a store through a read-only capability, a misaligned load, a misaligned store and a load
through an untagged base all retired with values and no trap. The claim-auditor read the waveform independently:
the block FIRES (21 exceptions raised, causes 24/27/28) and the load unit drops them — it pops the request in
the cycle the exception is presented and looks for one only in the next (`load_unit.sv:423-424`, `:718`; the
store unit `:349`; the MMU forwards unregistered, `cva6_mmu.sv:514`). One was delivered, because a second
faulting load held the signal across the boundary. **Every exception the LSU generates itself is lost unless
something re-asserts it one cycle later**, and the stock `rv64mi-p-ma_addr` fails the same way with capmode
never set: the loss predates the capability check.

**For the safety matrix (§7r's four plain-data-access rows, the S1S2 bundle's scope note):** unsupported on this
configuration for two independent reasons — the privilege gate keeps domains off the block, and R-34 loses the
block's exceptions at every privilege — and enabling the gate would not have enforced them. The reading "live
for the monitor's own accesses" (the RTL lane's note, endorsed in the first version of the S1S2 scope note) is
superseded. The capability-access rows stand: `LDC`/`STC` run the DYN unit's node-validity query with no
privilege gate and no LSU exception (E1's s9 REVOKE fault in every repetition). Later the same day the RTL lane closed both
residuals at the flashed revision: a store at the bound lands past the buffer (the corrupting direction), and the
misaligned drop is independent of translation (witnessed identity map; R-34's folder). Not measured: the board itself. History note:
`docs/history/15-09-2026_lsu-exception-lost-on-immediate-grant.md`.

### §7y — F5 of the follow-on plan: M2's bounded diagnostic, the dependent chase on silicon (boots sw8x-r1f5-b1…b4, 2026-09-15 13:18–14:32)

**Design.** `--series chase` in the R1 harness (build9 `fdd3029ff0f96680`, the emulator pass on record): N 64-byte
records holding the INDEX of the next in a seeded Sattolo cycle (seeds 1/2/3), a separately counted lookup array
of capabilities, two warm-up traversals, then 100,000 timed dependent accesses; the cold first traversal reported
apart; checksum and cycle closure verified on every point. Arms: **custom-spatial** (P: one alias per record, 6
nodes live), **custom-sublet** (S: a leaf and an alias per record, about 2N+4 nodes live), **data-only** (D: the same
chase by integer arithmetic on one base, no lookup, the labelled non-protecting ablation). Working sets 16 / 64 /
256 / 1024 / 4096 records (1 KiB – 256 KiB of records; the lookup array is 16 B per record beside them). 45
invocations over four boots, a fresh domain each, seeded permutation, at most four sublet invocations per boot
(node budget); every boot's controls 4/4, every invocation's `ran` code `0x4EB1xxxx`; 225 records, 15 runs per
point over four boots and three seeds, 0 warnings, all completed. Bundle: `experiments/results/M2/fpga-2026-09-15/`
on the board branch (`analysis/medians.py` rerunnable).

**The pre-registration was mis-specified, and the correction was written before the numbers were read** (the F5
correction in the plan, 14:00; the bundle carries the original text verbatim, then the correction). The timed
access is `cur = *lookup[cur]`: an LDC whose ADDRESS capability is the lookup array's capability, then a plain
load through the loaded record capability. On this RTL the DYN unit's node-validity query is on the LDC's address
capability only (Q-11: a loaded capability's node is not queried; the plain load's LSU check is gated and its
exceptions are dropped, R-34). So the access path queries ONE node per access in both capability arms, and the
harness's `touched=N` field for the sublet arm is a label. `M2-access-path.md:29-33` anticipated exactly this:
"if no controlled representation exists, publish the working-set series without claiming an isolated node-cache
knee" — the contingency clause fired as written. The queried-set series (the record holding the next capability,
a legal but different shape) is deferred behind M1.

**Reading, under the corrected scope (cycles per access, median of 15 runs; min–max in the bundle):**

| records | custom-spatial (6 live nodes) | custom-sublet (2N+4 live nodes) | S/P | data-only (no lookup) |
|---|---|---|---|---|
| 16 | 18.00 | 18.00 (36 nodes) | 1.0000 | 10.00 |
| 64 | 18.00 | 18.00 (132) | 1.0000 | 10.00 |
| 256 | 18.00 | 18.00 (516) | 1.0000 | 10.00 |
| 1024 | 61.37 | 61.39 (2,052) | 1.0003 | 41.84 |
| 4096 | 88.45 | 88.44 (8,196) | 0.9999 | 49.25 |

1. **The cost of a node-validity query does not depend on how many nodes exist in the table.** Custom-sublet and
   custom-spatial are INDISTINGUISHABLE at every working set — deviations 0.000 / 0.000 / 0.000 / 0.033 / 0.011 %
   against cross-boot spreads of 0.00 / 0.00 / 0.03 / 0.25 / 1.25 %, every deviation inside its own spread — while
   the sublet arm carries 36 to 8,196 live nodes against the spatial arm's 6: occupancy varied 1,366× with no
   measurable cost difference. That is direct
   evidence the query is an indexed read (the RTL lane's `get_rev_node`: one 16-byte read, no walk), and it
   answers "does this get slower as the table fills?" with a measured no, up to 8,196 live nodes (12.5 % of the
   65,532-node table). It says nothing about a growing QUERIED set (one node was queried per access) and nothing
   about node-cache sizing, which the protocol forbids inferring from a mixed knee.
2. **The lookup LDC costs one dependent capability load, and at DRAM sizes exactly one more DRAM access — and this
   is a mutual validation with E4, not a consistency check.** At 4096 records (records 256 KiB, lookup 64 KiB)
   M2's derived extra cost is 88.44 − 49.25 = **39.19** cycles; E4's independently measured dependent-load delta
   is 48.2 − 9.0 = **39.2**. Two harnesses, two access shapes, different boots, agreeing to 0.03 %: E4's
   calibration and M2's decomposition validate each other. In the data cache the capability arms pay 8.00
   cycles over data-only (18.00 vs 10.00; 7 vs 6 instructions per access) against E4's 9.00-cycle dependent
   load — the weaker of the two comparisons. The query adds nothing measurable on top of the load in either
   regime. At 1024
   records (records 64 KiB, lookup 16 KiB) the gap is 19.5, half a miss: the lookup array partly survives in the
   32 KiB cache beside the records.
3. **The data-only arm reproduces E4's calibration** (10.00 / 41.84 / 49.25 against E4's 9.00 / 40.8 / 48.2 plus
   the chase's own index arithmetic), which is the positive control that the working-set axis measures memory
   residency here as it did there. Cold first traversals (28 / 15 / 24 / 56 / 81 cycles per access for the
   capability arms, 24 / 7 / 14 / 38 / 46 for data-only) are in the bundle and not interpreted.
4. Cross-boot precision: spread 0.00–0.03 % below 1024 records, 0.25 % at 1024, 1.25 % at 4096 (DRAM); the
   points are read as their medians, and no ratio is quoted tighter than its point's spread.

**Claim scope for the paper (the bundle's `claim_scope`):** the record's index load carries no temporal query on
this bitstream; the lookup's LDC runs the DYN unit's query on the lookup array's node at every privilege level;
the series measures that one query under a growing number of LIVE nodes, not a growing queried set; no
node-cache knee or node-size inference. The finding to carry: **the temporal check on the access path costs one
indexed read whose price does not grow with the table's occupancy; a growing alias set costs nothing on the
access path at this scale (indistinguishable arms, not "flat to 0.03 %").** Node budget per boot ≤ 80 % of 65,532 (the four boots minted 12, 12, 12 and 9
invocations' worth, well under). Firmware hashes per boot are in the manifest (each boot was re-baked); the
domain image is build9 in all four.

## Revocation walk cost vs. dead nodes crossed, with and without the chain splice (simulation, 2026-09-16)

Cycle-accurate RTL simulation (Verilator), not silicon. Matched pair: the control tree's HEAD **is** the
merge-base of the splice branch, and the two differ in one source file. Memory latency non-zero
(`S12_MEM_DELAY=12`; see the label correction below before quoting any delay figure).

| dead nodes crossed by the walk | unspliced (cycles) | spliced (cycles) |
|---:|---:|---:|
| 8 | 273 | 328 |
| 64 | 441 | 328 |
| 160 | 729 | 328 |
| 512 | 1,785 | 328 |
| 1,024 | 3,321 | 328 |
| 2,048 | 7,632 | 777 |
| 3,072 | 96,822 | 516 |

**Unspliced: exactly 3.000 cycles per dead node** (`cost = 3N + 249`, exact at ten rungs from N=8 to
N=1,024). **The fit range is N ≥ 8 and the intercept must not be quoted bare as a fixed cost:** two
rungs below it (N=6, 7) sit exactly +91 above the fit, caused by the write-through dcache write
buffer — halving `WtDcacheWbufDepth` from 8 to 4 moves that pair to N=2,3 while leaving every rung
from N=8 up byte-identical. **Extrapolating the fit below N=8 fails in both
directions** — it over-estimates by up to 196 at N=2..4 and under-estimates by 91 at N=6,7 — so it is
neither a safe lower nor upper bound on small-revoke cost. **Spliced: exactly 0.000** — 328 cycles at six different N, identical to the
cycle. Fixed cost of the splice ≈ 79 cycles; **crossover at N ≈ 26.**

**The 3 cycles/node is an L1-hit cost and a LOWER BOUND on the saving.** The dcache holds exactly 2,048
nodes (32,768 B, 128-bit lines, one 128-bit node per line); the linear fit holds to 1,024 and breaks at
2,048. One SQLite speedtest1 run mints 43,355 nodes = 21× the dcache, so the workload sits entirely in
the cold regime, which this ladder reaches only at its last rung (there, 96,822 vs 516 = 188×). **The cold per-node slope from THIS ladder (87.1) is RETRACTED** — its segment crosses the warm/cold
boundary (N=2,048 is still 84 % warm), so it measures the knee. The cold figure to use is the board
lane's Q4 silicon fit: 25.45 cycles per node walked, R² = 0.999969 over eleven points wholly inside
the cold regime. The 3.000 warm slope is unaffected and rests on ten exact points.

**Instrument caveat that affects every delay figure in this document.** `S12_MEM_DELAY` is truncated to
four bits by `stream_delay.sv` (`CounterBits = 4`), so the widely-quoted `=40` / "40-cycle memory"
realises as **8**. Values ≡ 0 mod 16 realise as LESS delay than define 2 (measured at 16: identical
to the true-bypass run). Usable range 2..15. **The knob is a period-16 sawtooth, not a monotone dial** — measured totals:
define 0 → 708, 2 → 1,415, 12 → 3,427, 16 → 1,004, so turning it up from 12 to 16 turns latency down. This is a magnitude
label, not a retraction of any result that rests on latency being non-zero.

**Splice benefit at scale (simulation, cold, 2026-09-16).** Rungs placed wholly past the crossover:
unspliced revoke 167,498 / 294,367 / 403,353 cycles at N = 4,096 / 6,144 / 8,192 dead nodes crossed,
spliced **399 / 516 / 481** — flat to 0.02 cycles/node, **839× at the largest rung**. The attribution
needs no model: the revoke that *kills* the nodes differs between the two trees by exactly **+4 cycles**
at every rung, so the entire difference is the walk over corpses. The unspliced cold slope from this
ladder (57.6 cyc/node) characterises the testbench's fixed-delay memory model rather than the design,
is not converged, and **must not be reconciled against the 25.45 cyc/node silicon figure** — different
memory systems. For the cold per-node cost, use the silicon number.

## M1 on silicon — node reclamation: four arms, twelve repetitions, and the one condition the hardware will not let us measure (boots 2026-09-17 … 2026-09-21)

All numbers are cycles at an **unclosed 25 MHz clock** on `caplifive_m1_054cea69b.bit` (RTL `054cea69b`,
WNS −8.307, 90,379/174,609 endpoints failing). Platform numbers, not design numbers.

### What is established

**Permitted reuse, demonstrated rather than inferred.** One boot performed **1,314,737 allocations
against a 65,532-index pool without exhausting it** — 20.1× the pool. Reuse is not an inference: without
it the first arm cannot finish. The pool does not reset between invocations within a boot (R-12).

**Accounting reconciles, per snapshot and not merely at the end.** `minted − revoked = 31` — exactly the
fixture's node count — on **every snapshot of every arm of every boot**, and `alloc == revoked` exactly
on each completed arm.

**Minting cost is flat and O(1) in cumulative allocations.** `take_cyc/n` over 159 snapshots per arm,
each an average of 4,096 allocations, from allocation 4,096 to 651,264:

| arm | take/n | sd | drift, first tenth → last tenth |
|---|---|---|---|
| `drop` | **72.029** | 0.013 | 72.024 → 72.028 |
| `ring` | **72.006** | 0.005 | 72.004 → 72.007 |

**Repeatability: three boots of one image agree to three decimal places.** Spread across repetitions,
same image throughout:

| arm | take/n spread | give/n spread |
|---|---|---|
| `drop` | **0.000** | **0.000** |
| `ring` | **0.000** | **0.000** |
| `pressure` | 0.001 | 0.007 |
| `release` phase 1 | 0.001 | 0.068 |

### The release cost is a property of GLOBAL PLACEMENT — do not quote it without its image

`give_cyc/n` for the **identical** `pressure` arm, same capacity, same invocation position, on three
images that differ only in where the globals land:

| image | `m1_ret_alias` | give/n |
|---|---|---|
| `249cfda958f22f16` | `0x423170` | **71.052** |
| `502f5ca1029904e6` | `0x4231b0` | **101.049** |
| `29d9099326304ee5` | `0x423180` | **130.041** |

Within an image the cost is the same whatever the arm and reproduces across boots to 0.000; **between
images it moves 83 %**. A 16-byte shift moves every global by one 16-byte line, and one set in a
32 KiB/8-way/16-byte-line D-cache. The plausible mechanism is cache-set conflict between the node table
and the fixture's globals; **that mechanism is not established here, only the dependence on the image.**
`take_cyc/n` is unmoved at 72.00 across all three and is the quantity that can be quoted.

**Retracted 2026-09-19:** an earlier reading of this data as "give ≈ 71 when the obsolete reference is
retained and ≈ 103 when dropped" does not survive the layout control and is withdrawn.

**Filed as a defect with its own folder, 2026-09-22:**
`capstone/tests/fpga-repros/RTL-give-cost-tracks-global-placement/`. It carries the matched pair (boot 7
running boot 1's list on boot 2's image, `take_cyc` **bit-identical at 294,912** while `give_cyc` goes
291,427 → 533,056), the raw transcripts, and the refutation of the set-conflict mechanism — the set
indices rise 23, 24, 27 while the cost goes 71, 130, 101, which is **not monotone**, so nothing here
licenses "cache-set conflict". Anything quoting these numbers should cite the folder, not this section.

### Retain-pressure: the buffer never bought pool coverage

**Retracted 2026-09-19.** The retain-pressure arm was reported as holding a stale reference to
43,296/65,532 = 66 % of the pool. Retained references are **not** distinct indices: `give(i)` frees a
node to a LIFO free list and the very next statement `take(i)` pops it back, so roughly **`M1_LIVE` = 16**
indices recycle however large the buffer. Refuted by measurement already on file — the 20.1× pool
turnover above is only possible if indices recycle. **`M1_LIVE`, not `M1_MAXRET`, sets coverage**, and
the protocol's "fraction of distinct indices covered" rests on that correction.

### Condition 3 is UNMEASURABLE on this silicon, and that is a hardware finding

A revoked capability still **reads and writes** the storage its object gave up, at every age tested
(2,706 / 1,353 / 0 reuses since), returning the **current occupant's live data** (`is_live_data=1` on
every probe, checked against a witness the harness records as the arm runs), and a byte stored through
it is visible through a **live** alias to the same storage. No trap; both `k800` controls pass.

The emulator refuses the identical instruction in the identical image (`cause 24`, *"`x[rs1]` is not a
capability"*). R-34 and R-24 are **excluded**: their fix `c77c65324` is in the flashed image, proven on
the board by a cause comparison — emulator cause 24 at offset `0x42b4`, board `mcause` 24 at offset
`0x42b4`, same instruction.

**CORRECTED 2026-09-21 — "the LSU path does not check tags" is superseded, and the mechanism is now
known.** The LSU path *does* check the tag: an untagged `rs1` raises cause 24 at
`load_store_unit.sv:973-975`, and cause 24 was never observed, so the stale alias was still **tagged** on
silicon. What fails is the **revocation** clause. `load_store_unit.sv:966-971` keeps a **single
core-wide** tracked revnode id and re-adopts any access presenting a different id as VALID; with 16
rotating slots nearly every access presents a different id, so cause 25 can never fire. Bounds (28) and
permissions (27) survive because they are read from the capability's own metadata. The module is
settled by cause **28** itself: the CPMP data check is gated `ld_st_priv_lvl_i != PRIV_LVL_M` and can
emit only causes 5 and 7 (gate `pmp_data_if.sv:293`, causes `:297-298`), so 28 can only be the M-gated block's. Domains run
at **M** — entering a domain does not change privilege (`priv_lvl_d` has six writers in
`csr_regfile.sv`, none on a capability or domain-switch path; `capstone_dom_switcher.anvil` has zero
`mstatus`/`priv`/`mpp` references).

So the instrument that would show a stale reference being refused has no enforcement to observe.
Condition 3 is **answered on the emulator with a positive control and unmeasurable on this bitstream** —
not failed. Full report: `capstone/tests/fpga-repros/R35-revoked-reference-retains-authority/`.

### Condition 3 MEASURED on the R-35 fix bitstream (2026-09-24): the stale reference is refused, and live ones are not

On `caplifive_r35_4ad0df694.bit` (RTL `4ad0df694`, identified by label and by behaviour), N=1 per arm, the
same two images as before the reflash:

| | on `054cea69b` | on `4ad0df694` |
|---|---|---|
| stale alias, image `35fb3fec3196841b` | reads the current occupant's data (`is_live_data=1`) | **traps, cause 25**, at the stale read (`+0x4354`), `tval` = leaf[0] |
| live alias to the same leaf, image `aed492ab985653f3` | read commits; the later mint traps 26 | **identical** |
| ~43k earlier live-alias accesses in each run | commit | commit |

So Condition 3 is now **measured on silicon, and holds on this probe**: a revoked reference no longer reads
another object's storage, and the live path is unchanged.

**A second reading, on `caplifive_r42_6cbdaeeb4.bit` (2026-09-25, boot r42b2, the R-42 acceptance B2):** the
same stale-probe image `35fb3fec3196841b` traps cause 25 at `+0x4354` with `tval 0xac100000`, identical to
the reading on `4ad0df694` (`ladder-revival-2026-09-22/r42-acceptance-r1boots.result-lines.txt`). So the
stale arm reads the same on two bitstreams, N=1 on each. The live-alias image `aed492ab985653f3` has
not been run on R-42. The deny arm is no more observable on R-42 than it was on `4ad0df694`: R-42 keeps
deny-on-miss (R-43), so this reading cannot tell recognised-as-revoked from denied-on-miss either.

**On R-43 v2 the question is mostly answered.** See "Part A on R-43 v2" in the R-42/v2 part of this doc: the stale
read is refused 3/3 and the stale WRITE 2/2. Each boot's refusal record reads the probe-path arm, not a
deny-on-miss. The record keeps the first refusal since reset, so this is not proven to be the stale access's own.

Limits the numbers must carry:
- **Why** the access was denied is not observable. Cause 25 has three arms on this RTL, one of them
  deny-on-miss, which is the expected route for an id reissued thousands of times. The silicon shows
  *denied*, not *recognised as revoked*.
- **Which** probe age trapped (k=0 or k=21648) is lost, because a fault still wedges the domain (M-1).
- **Not reached on silicon:** the stale write (the read traps first; refused in simulation) and false-deny
  rates under a large live-id population.

Result lines: `capstone/tests/fpga-repros/R35-revoked-reference-retains-authority/results/board-4ad0df694.result-lines.txt`.
**Do not compare `take_cyc`/`give_cyc` across this reflash:** loop layout effects (R-42) and global
placement (`RTL-give-cost-tracks-global-placement/`) both move them.


## R1 on silicon — release-to-reuse cost: proportional to affected NODES and to nothing else varied (boots sw8x-r1-b1…b8, 2026-09-21)

Completes the campaign §7t opened with boot 1 of 8. Image `1b7a04fe237e1580` (entry `0x410000`),
bitstream `caplifive_m1_054cea69b.bit`, monitor `2dcd3a5`. **90 invocations over 8 boots, 420 point
records**, every one `ok=1 bad=0`; zero refused, zero wrong survivors; both `k800` controls `retval=4`
in all 8 boots; no stalls, one boot banner each. A repetition is a **fresh domain**, so each is its own
invocation. All 18 (arm, series, pattern) combinations were validated on the emulator before any boot.
Bundle: `experiments/results/R1/2026-09-21-release-cost/` in the nested-allocators-paper repo.

### The result

| axis varied | held fixed | slope | R² | reading |
|---|---|---|---|---|
| **affected nodes** (shared) | bytes, depth, heap | **22.91 cycles/node** | 0.99966 | proportional |
| **affected nodes** (combined) | bytes, depth, heap | **15.92 cycles/node** | 0.99967 | proportional |
| released **bytes**, 4 KiB → 1 MiB | nodes at `nd=32` | 3.6e-05 /byte | 0.069 | **no dependence** |
| unrelated **heap**, 0 → 4 MiB | the released set | 7.7e-06 /byte | 0.027 | **no dependence** |
| delegation **depth**, chains 1/2/4/8 | **node count at 47** | −0.73 /level | 0.003 | **no dependence** |
| **object** size, 16 B → 4 KiB | one released leaf | −0.0009 /byte | 0.080 | **no dependence** |
| *fill* vs bytes — **POSITIVE CONTROL** | — | 1.8125 cycles/byte | **0.9999999993** | proportional |

**The positive control is what makes the four nulls admissible.** On the *same records*, the same
instrument resolves a byte-proportional quantity at R² ≈ 1.0. A flat revocation cost is therefore a
property of revocation, not a blind axis. The driver pre-registered the alternative explicitly — *"`rv`
flat in n if the RTL's revoke is O(1) (~100-200); a rise with n is the node-linear finding R1 asks
about"* — and it rises.

**The depth null is isolated, not joint.** R1 step 3 requires the affected node count be checked before
a depth effect may be claimed; measured node count is **47 at every depth level**, so depth varies with
nodes genuinely held fixed.

**Bookkeeping is node-linear too and pattern-independent** — 28.54 cycles/node shared, 28.79 combined
(R² 0.9987 / 0.9991) — which locates the shared-vs-combined difference (22.91 vs 15.92) in revocation
rather than in the API work around it. The spatial arm has `rv = fl = in = 0` in all 210 of its records,
by construction.

**Repeatability**: across the five fresh-domain repetitions of each of 42 Sublet cases, median spread
**7.8 %**, max 39.5 %. The large spreads are all at small `rv`; at `nd=512` independent boots agree to
1.6 % and 0.4 %. Fitted intercepts are near zero (+43.5 shared, +5.8 combined), consistent with a fixed
~50-100 cycle measurement overhead rather than variable per-node cost.

### What this does NOT establish

- **Every point is cache-resident.** `nd` reaches 512; the revocation node table's cache-resident
  capacity is **2048 nodes**, and a node is exactly one 16-byte line (`CVA6ConfigDcacheLineWidth = 128`,
  and the revnode stride is `{…, 4'd0}` = ×16 in `ex_stage.sv`). So **22.91 cycles/node is a warm
  figure.** ~~It is a lower bound on the cold one, and crossing 2048 is a separate experiment.~~
  **SUPERSEDED 2026-09-22 — that experiment ran.** The cold constant is **28.15 cycles/node**, +23 % on
  22.91, and the approach to it is a ramp rather than a step. See *"R1's fit range"* at the end of this
  document. The bound was right in direction and modest in size.
- **The bitstream's timing does not close** (WNS −8.307, 90,379 failing endpoints). No cycle count here
  separates a design property from an artefact of this build.
- **R1 step 1's invalid-access companion is UNMEASURED on this bitstream, not passed.** It requires an
  access through a released reference to trap, and **R-35** is a defect in exactly that check on exactly
  this path. Measurable on the emulator, which enforces. Same standing as M1's condition 3. **Its
  absence is not a safety result.**
- Comparator arms outside Capstone's own two (custom-spatial, custom-sublet) were not run.


## R1's fit range — the revocation constant COLD is 28.15 cycles/node, and the approach is a RAMP (5 boots, 2026-09-22)

**Bundle** `experiments/results/R1/2026-09-22-cold-coefficient/`, manifest
`R1-2026-09-22-cold-coefficient`, **60 records over 5 fresh boots**, bitstream
**`caplifive_m1_054cea69b.bit`**, monitor `2dcd3a5`, harness image `46f99c7b5bf2556e`. Each boot ran one
repetition of the whole 12-point `wide` series; controls read 4/4 on every boot and each boot has its
own firmware hash, so these are five independent samples and not one run relabelled.

This is **not a separate study**. It is R1's fit range: the same harness, the same metric, the series
extended across the node table's cache-resident capacity. R1's release-cost series stops at `nd = 512`,
entirely cache-resident, which is why its 22.91 was explicitly a warm figure.

### The result

`rv` is the revocation bracket; `nd` is nodes destroyed. Medians across the five repetitions:

| `nd` | `rv` | `rv`/`nd` | step |
|---:|---:|---:|---:|
| 64 | 1,258 | **19.66** | — |
| 256 | 5,339 | 20.86 | +1.20 |
| 512 | 11,289 | 22.05 | +1.19 |
| 1,024 | 24,190 | 23.62 | **+1.57** |
| 1,536 | 36,565 | 23.81 | +0.18 |
| 1,792 | 43,176 | 24.09 | +0.29 |
| 2,048 | 51,390 | 25.09 | +1.00 |
| 2,304 | 59,472 | 25.81 | +0.72 |
| 3,072 | 82,560 | 26.88 | +1.06 |
| 4,096 | 113,643 | 27.74 | +0.87 |
| 8,192 | 230,544 | 28.14 | +0.40 |
| 16,384 | 461,246 | **28.15** | +0.01 |

Three things, and the third is the one that was not predicted:

1. **The cold constant is 28.15 cycles/node**, against 19.66 at the warmest point — **1.43×**. Measured
   against R1's published 22.91 it is **+23 %**.
2. **It saturates.** 8,192 → 16,384 moves the constant by **0.034 %**, across a doubling that adds 8,192
   nodes. There is no further cliff above the table's capacity.
3. **The approach is a RAMP, not a STEP.** The largest single interval is +1.57 cycles/node at
   `nd = 1,024`, which is **18.5 %** of the total 8.50 rise — and it occurs *below* the 2,048-node
   capacity, not at it. A pure capacity effect predicts most of the rise concentrated at one boundary.
   Whether this was a step or a ramp was **deliberately left unpredicted** in the pre-registration,
   precisely because it is what separates pure capacity from capacity plus something else.

### The pre-registered ~5× is REFUTED

`drivers/lists/b3-cold-coefficient.README.md:33` predicted the deep-cold points would rise *"toward
~5×"*, reasoned from the 9.00-vs-48.2-cycle dependent-load gap. The measured figure is **1.43×**. The
prediction was wrong by a factor of about three and a half, in the direction of over-estimating the
penalty.

That reasoning treated every crossed node as an independent dependent load at full miss latency. The
data says the walk recovers most of that — consistent with the nodes being crossed in index order, so
the access stream is sequential rather than pointer-chased once the subtree is large.

**This is a pre-registration working, not a retraction.** The ~5× was never written into a claim; it
existed only in the pre-registration, which is where a number you are about to test belongs. The
positive control held throughout: `bk` and `fl` rise across the identical records (2,187 → 475,545 and
7,133 → 1,900,242), so a flat `rv` would have been a property of revocation and not a dead instrument.

### What this does and does not license

- **Quote 28.15 cycles/node for a revocation that exceeds the node table**, and 22.91 for one that fits
  inside it. Quoting either without its range is what this section exists to prevent.
- **It does not establish a wall-clock cost.** The bitstream's timing does not close (WNS −8.307), so
  no MHz-normalised or wall-clock figure may be derived from any cycle count here.
- **It does not separate the mechanism.** That the rise begins below the capacity boundary says a pure
  cache-capacity account is incomplete; it does not say what the remainder is. Nothing here attributes
  it, and the ramp is reported as measured rather than explained.

## The SQLite 3.22.0 temporal-bug corpus, control arm, on R-43 v2 (boots r322-b1a/b1b/b2a, 2026-10-01)

Folder: `tests/rtl-smoke/repro322-silicon-2026-10-01/` (pre-registration, images, result lines). The corpus is
`ports/sqlite/repro322` (PR #171/#174): SQLite 3.22.0 driven to freed-then-used paths on UNPROTECTED Capstone
(memsys5 and lookaside, nothing revoked). The cases were rebuilt in the silicon config, each at its own entry
VA, and checked under QEMU with `CAPSTONE_GP_FABRICATE=0` and the board's own host first.

| cell | row | silicon | against the emulator |
|---|---|---|---|
| SQLite 3.22.0 base domain | - | completes, all five markers, 3/3 boots | identical |
| wschema, blobwrite, mem5design, blobclose, jsoneachstatic, jsoneachroot | 8, 20, 25, 5, #174 ×2 | return, `<tag> NOTRAP done` | domain output identical line for line |
| backupattach | 15 | mcause 24 at `sqlite3BtreeUpdateMeta+0x48` | the same instruction |
| detachtrig | 4 | mcause 24 at `sqlite3DropTriggerPtr+0x154` | the same instruction |

- **SQLite 3.22.0 runs on silicon.** Until now it had passed only the silicon-config QEMU gate.
- **The corpus's control-arm verdicts for these eight rows are not emulator artifacts.** Unprotected Capstone
  runs six real temporal bugs to completion on the RTL, and the two faults are layout faults (an untagged
  operand), not temporal enforcement. That is the baseline a Sublet arm would be measured against. No Sublet
  arm has run.
- **First boot void as a subject reading:** the corpus harness `delin`ed two non-linear capabilities, which
  wedged on silicon (ISSUES S-02/S-15). It is fixed with the same compile-time guard
  `sqlite_capstone_domain.c` uses, and the corpus's own QEMU image is byte-identical with and without it.
- **N = 1 per cell.** Rows whose reachability is unproven (1, 3, 6, 11, 12, 13, 17, 22) were not run. Rows
  10, 19 and 24 (extra translation units) are batch 2, not yet built.

## M1 on R-43 v2 — all four conditions in the same boots, node turnover read off the refused capability, and a validity scan (boots m1v2s-1…5, m1tw-1…7, 2026-10-01/02)

Bundles: nested-allocators-paper, branch `board/silicon-evidence`, at
`experiments/results/M1/2026-10-01-v2-series/` and `.../2026-10-01-v2-turnover-witness/`. Each holds the
pre-registration (`work-order.md`, audited before its boots), the result lines and the analysis.
- Bitstream: `caplifive_r43_8f6a0af.bit` (capstone-ariane `8f6a0af98`, timing failing, WNS −9.595 ns).
- Monitor `2dcd3a5`, buildroot `d04bd83`, host `2c9e82d1`.
- Harness: `sublet/r1/r1_slots_pools.c` with two run-time probes, both off by default:
  - `M1_PROBE_RT`: one stale or live access through a single instruction;
  - `M1_LCC_SCAN`: a non-faulting `lcc` selector-0 validity query.
- Lane: `lane/board-m1v2`.

### The four conditions, measured together on the resident bitstream

| condition | silicon reading |
|---|---|
| permitted reuse | drop and ring reach 10C (655,320 allocations) against the 65,532-index pool in every boot, with no exhaustion |
| accounting | `minted − revoked = 31` on all 2,136 snapshots of 26 invocation-phases |
| stale operations | after all four Design arms in the same boot, ONE stale access per boot is refused at the probe's own instruction with cause 25 (READ age 0, WRITE age 0, READ age 2), while the same instructions through live aliases succeed in every boot (reads return the live data; a write of 0xA5 reads back as 165; the write's live control is at slot 15, the stale write at slot 0) |
| pressure | `stop=buffer alloc=43297` (the pre-registered clean null); release enters phase 2 at 43,290 and ends at 51,948 |

### Node turnover, read directly

- **The refusal record.** It latches the refused capability's OWN `{generation, index}`
  (`load_store_unit.sv:1470-1472` at `8f6a0af98`). On m1v2s-4 it read generation **1,352** at index
  head − 1, with serving_idx head − 16 (post hoc: seven invocations ran first). That is consistent with the claim-auditor's corrected model of the rev-node
  allocator: each slot alternates between two nodes, so 32 indices are in play. On that model the refused
  reference was minted on an index already reissued 1,352 times. The attributable reading is the
  single-probe boot m1tw-4.
- **The validity scan.** At every allocation it asks the rev-node unit whether the alias revoked one
  statement earlier is still valid; its node has just been reissued. Over three boots (m1tw-1..3) that is
  4,217,652 queries: **no stale reference ever read valid, every live one did.** The fixture alias read
  invalid on all 263,607 queries. A 14-bit wrap would have read it valid twice per long arm.
- **Two limits on the scan.**
  - A validity query is not an access: per-access refusal is the cause-25 evidence.
  - The emulator cannot check any of this, because its `lcc` selector 0 is a constant 1.
- **Attributable refusals (m1tw-4 read, m1tw-5 write, each alone after k800).**
  - Cause 25 at the probe's instruction, tval[9:0] 0x3c0 (slot 15).
  - The record holds **generation 1,352 at index 136**, with head 137 and serving 121.
  - The generation and the relations index = head − 1 and serving = head − 16 were predicted before the
    boots. The head itself fixes B = 100.
- **Retirement at generation 16,383, not a wrap, for the 32 indices one ring arm drives (m1tw-6).**
  - The boot read head 169, serving 144 and refused (4,094, 153), i.e. B+69 / B+44 / B+53.
  - A 14-bit wrap would read B+37 / B+12 / B+21: 32 lower on all three, the 32 retirements' replacement
    bumps.
  - B comes from m1tw-4. The boots ran 4 → 6 → 5 and m1tw-5 re-read head 137 after m1tw-6.
  - m1tw-7 (a short ring arm that never reaches 16,384) controls the borrowed B directly: head 137, serving 120, refused (10,239, 121), exactly the shared-pre-history prediction, so ring
    boots share m1tw-4's pre-history.
  - Permanence of retirement is the RTL (`capstone_rev_node.anvil:59`, `:66-67`).

### Cost: what the bridges attribute to v2

On the identical `054cea69b` images (`1b7a04fe`, `249cfda9`), one boot each on v2:
- **The give bracket reads about +4 cycles** on drop, pressure and release phase 1 (103.058 → 107.057,
  71.052 → 75.066, 71.827 → 75.782).
- **The take bracket is unchanged** on those arms (72.029 → 72.029).
- **Phase 2 shows the cost MOVES rather than grows.** Its take+give over 8,672 operations is unchanged to
  6 cycles in 1.56 M, while about 3.9 cycles per operation move from take to give.
- So the +4 is quoted as **a reading of the give BRACKET**. Whether a give got slower, or cost moved into
  the bracket, needs an outer per-iteration bracket.
- Ring's +4.4 is unproven at N = 1, since ring give varies more than the band on v2.

On the probe image `eb3ed1e3`, mint cost differs by INVOCATION, reproducibly to ≤ 0.01 over three boots:
drop 96.0, ring 73.0, pressure 84.0, release 73.0. Arm and boot position are confounded. Not explained;
it is with the RTL lane. **Quote a v2 mint cost with its image, arm and position.**

**Provenance incident (m1v2s-3).** That boot's wrapper script was edited while it ran. Bash then
re-executed a fragment without the bitstream settings, which hard-stopped BEFORE booting but overwrote
the original run's log and driver.log. The result lines had been extracted before the overwrite, and
the original boot.txt survives. The image identity for that boot is asserted from the schedule and
the content.

### What this does not establish

- Anything in S-mode: R-44 is open.
- Retirement for indices other than the 32 one ring arm drives.
- Whether the give-bracket +4 is added cost or cost moved between brackets.
- Wall-clock figures.


## S1 on R-43 v2 — SQLite's lookaside and memsys5 use-after-free, refused on silicon (boots s1sql-b1a…b3a, 2026-10-02)

**Bundle:** nested-allocators-paper, branch `board/silicon-evidence`, at
`experiments/results/S1/2026-10-01-sqlite-a1-silicon/`. It holds the audited pre-registration, the
verdict lines and the emulator repetitions. The board folder is
`tests/rtl-smoke/s1-sqlite-silicon-2026-10-01/`: cells, `build-images.sh`, `SHA256SUMS` and the parser.

**Images.** A1's six probes (`experiments/a1-sqlite-reuse/probes.c`) run in the MEASUREMENT harness
(`speedtest1_measure.c`, `-DSPEEDTEST1_PROBE_RT=1`, the probe chosen at run time by `--s1-probe n`).
That way one image earns its emulator pass record with the benchmark and still runs a probe that
faults by design. The geometry is the P1 cells'.

| arm | image | entry |
|---|---|---|
| memsys5, unprotected | `611df066a69668b7` | 0x810000 |
| Sublet | `483f764c8d691b3c` | 0xc10000 |

**Boots.** Each boot ran k800, the six memsys5 cells and three returning Sublet cells, then ONE
Sublet fault cell last.

| case | memsys5 | Sublet |
|---|---|---|
| lookaside slot read after `sqlite3_finalize` | reads the freed slot (3/3 boots) | **cause 25 at the probe's `lbu`**, record hit-dead (boot 1) |
| 4,096 B memsys5 block read after `sqlite3_free` | reads the freed block (3/3) | **cause 25 at the probe's `lbu`**, record hit-dead (boot 2) |
| another live block after a 4,096 B free / another slot after a finalize (adjacency intended, not observed) | read (3/3) | read (3/3) |
| last byte of a 128 B block / the byte past it (spatial) | read / read past the block (3/3) | read (3/3) / **cause 28 (out of bound) at the probe's `lbu`**, record EMPTY (boot 3) |

**Readings:**
- **SQLite's two allocators, under the Sublet port, stop a use-after-free at the access on silicon**,
  while the unprotected build reads freed memory there exactly as on the emulator.
- **Not a blanket deny:** the sibling cells returned in the same boot, on the same image.
- **The record.** In both lifetime boots the first cause-25 verdict since reset was hit-dead, a genuine
  revocation verdict per the RTL. Like the id, it is NOT attributed to the probe: ten invocations ran
  first.
- **The emulator reads cause 24 for these stale reads**, because it untags a revoked capability; the
  silicon reads 25.

**Limits:**
- The fault cells are N = 1.
- Before-reuse only.
- Survivors ran before the fault, not after it (M-1).
- The memsys5 and Sublet builds are two builds.
- Every other S1 Design case is still open.
- Whether probe 1's freed name lies in a lookaside slot on the Sublet arm is unresolved, because the
  port reorganises both allocators.

**Parser defects, all disclosed in the bundle.**
- One gated stop: the host's own monitor markers spliced a marker line mid-token. The parser now reads
  through `transcript.strip_markers`, and that fix was load-bearing for boots 2 and 3.
- An unsafe-success did not fail the gate. Found by the results audit and fixed.

## memcached 1.6.45 serves its milestone exchange and passes its full oracle by hash on silicon as a delegated application (boots B2a, B3c, B1f, b0-strtod, b0-printf; 776d9d859, 2026-10-05)
Plan: `docs/plans/b0-silicon-delegated-runtime.md` (B1, B1.0, B1.0b, B2). Every row was pre-registered before its
boot, and each board image is named by hash.

| milestone | image | firmware | board reading |
|---|---|---|---|
| printf (narrowed vfprintf) | b0-printf 0751dc622b9b78df | 8068f626e0d7 | 20 of 20 snprintf cases equal the host's, doubles included |
| strtod/atof/sscanf %lf (narrowed floatscan) | b0-strtod e7d30ad72f104eed | b15d76e38a54 | 23 of 23 bit-exact against the host |
| one pthread (a minted context) | B1e probe 29b82435ce095d98 | 69bd27fbb7c0 | created, stepped by the monitor with CSR events, joined with its value (124) |
| **memcached** (memcached + libevent + musl + runtime, one gp-captable full-LTO image, 781 KB) | ba7e6921cf27f2b6 | 4279572eceda | `VERSION 1.6.45`, `STORED`, `VALUE k 0 1` / `x` / `END` over loopback; SIGTERM -> exit 0 |
| **memcached, full oracle** (the port's scripted 8-connection session) | ba7e6921cf27f2b6 | 8a3c285be032 | transcript sha256 e0a254c47e7ee28c, 1,931,207 bytes: the native reference exactly; `STAT pointer_size 128`; job exit 0 (the board's wall clock set first, below) |

- memcached ran with `-t 1 -m 8 -o no_lru_crawler,no_lru_maintainer,no_slab_reassign,no_hashexpand`,
  unprivileged under capstone-job. Each of its system calls is delegated to the Linux launcher. The domain is
  supervised (quantum preemption with CSR events) and holds no PC-capability check after its first yield (ISSUES
  R-51).
- Silicon-only defects found on the way, none visible in capstone-qemu:
  - **M-14**, monitor: the managed data capability's top rounded up over the descriptor area. Fixed by aligning
    data_top.
  - **R-11**, first hit: the cursorless SPLIT encoding shortened a carved global in a 32 MiB region. Worked around
    by aligning the glue's carve.
  - In each case a matched pair with one change showed the fix on the board: the monitor for M-14, the glue for
    R-11. The R-11 change also moves the image's code by 160 bytes.
- The heap is level0 (per-object bounds, no temporal safety). Spatial or temporal safety numbers for memcached on
  silicon are not claimed here.
- **The full oracle (B3) passes by hash** once the board's wall clock is set.
  - The board's Linux boots at 1970 plus uptime: `date +%s` read 108 at 109 s of uptime.
  - memcached maps a negative expiry to an absolute time 30 days after the epoch. With the clock unset it keeps two
    such items, a 38-byte transcript difference. QEMU reproduces that byte for byte with its clock at `@400`.
- Native hard-float arithmetic on the board's Linux is not reliable on 776d9d859 (ISSUES S-18). The delegated
  application is soft-float and does not use the FPU, but a timing printed by a native program on the board (the
  harness's `stop_seconds`) is not evidence.
  - Checked for the speedtest1 ratios in this file: build-speedtest1-baseline.sh has built `rv64imac_zicsr` /
    `lp64` since its first commit (abe7c46e3f54, 2026-09-11). The baseline the board images carry,
    9a80c1cd2a576ed2, has no FP opcode in 217,577 instructions; the same scan counts 85 in a hard-float binary.
  - So ratios measured with it are unaffected.
  - The other native-on-board arms either paper cites were checked by the paper lane (2026-10-05) with an
    FP-opcode counter whose controls fire. This lane re-counted the three committed ELFs.
    - The ladder baselines (build-ladder-base-fpga.sh, -bare.sh) are rv64imac(_zicsr)/lp64. The committed native
      ladder ELFs have no FP opcode: R01 and R02 `ladder_perf_ctl` in 493 instructions each, ARCHIVED R14 `lpc` in
      551.
    - The SLT native baseline is a host oracle and never runs on the board.
    - The only rv64gc board build found, sup-bare-2026-10-03-ladder, has no FP result instruction (one `frcsr`, an
      fcsr read) and is cited by neither paper.
  - Still unchecked: boots before 2026-09-11, sw52 among them.
- ~~**R-52 (was S-18) is fixed on silicon** in caplifive_r51r52_0568f93a9 (flashed 2026-10-11)~~ **RETRACTED
  2026-10-11: native FP results are still WRONG on caplifive_r51r52_0568f93a9.**
  - The evidence: now() = tv_sec + tv_nsec/1e9 returned 0.09-1.99 while the same process's integer monotonic clock read 239.7-240.7 s (boot C, b3-clock-probe's hold arms: in[0] = now() read 0.2390064, 1.1527294, 0.092928; t0/t1 read 1.62747024/1.99347840).
  - What stands: the probe's arith loop reads 0 anomalies of 200,000 (776d9d859: 200,000 of 200,000). But that check
    tests only finite and not-going-backwards, and its loop issues both fcvt.d.l BEFORE the fdiv.d.
  - now() issues an fcvt.d.l while an fdiv.d is in flight and adds the two. The seconds term does not arrive, which
    reads as an FP writeback or forwarding case that R-52's fix does not cover. That is with the RTL lane.
  - ~~the harness's stop_seconds reads 1.07 (was inf)~~ Void: t1 comes from the same now().
  - ~~Native FP arithmetic on the board is now correct.~~ It is not. A native hard-float result on the board is still
    not evidence. (The paper's native-on-board numbers use no FP, as checked above.)
  - Separately, ISSUES S-19: FP registers a native process loads read back as its pre-load state after a blocking
    wait of >= 10 ms or ~1 s of execution. Candidate root cause: FP instructions never set mstatus.FS Dirty on this
    core, so the kernel skips every FP save (upstream CVA6 fixed the same bug in #2936). So even a correct native FP
    value held across a blocking call is not evidence on this bitstream.
- **R-51 is fixed on silicon in the same bitstream:** a domain's PC capability is enforced after a RETURN yield (the
  matched pair reads 0 / 0x1C / 0x1C, against 0 / 0xBAD / 0). The memcached B-series and its oracle hash are unchanged
  on it, and so is the supervision overhead (+0.666 %).

## The bounds encoder on silicon: R-54 observed, and R-11 on the heap (B4, caplifive_r51r52_0568f93a9, 2026-10-13)
- **R-54:** the full bounds scheme does not renormalise. A capability whose span, rounded to its granule, reaches the
  next power of two decodes about half short once its cursor leaves the base.
  - r54-bounds read 39, as pre-registered (lane b0-silicon-runtime 3b2c603fe8b0).
  - 65535 B decoded 32768, and 8191 B decoded 4096, after a cursor move of 8.
  - The controls 65536 B and 65471 B covered.
  - A real malloc(65535) decoded [-48, +32784).
- **R-11 on the heap:** that malloc(65535) read 3 bytes short AT BASE, because it straddles a 4 MiB boundary. The
  cursorless branch truncates its top, and the glue-only workaround does not reach the heap.
- **Scope:**
  - These are bounds READ BACK with lcc. No access was made through a short capability, so no fault is claimed.
  - QEMU reads every value exact: it keeps fat bounds.
  - The fixes are pending: the renormalisation for R-54, and the format move for R-11.

## mruby 4.0.0-rc2 runs on silicon as a delegated application, byte-identical to the native build on four steps (B5, caplifive_fpb_afcd19bea, 2026-10-15)
mruby is the second application of the virtual profile ported to the silicon ABI, after memcached. Details, the
pre-registration and the matched pairs are in plans/b0-silicon-delegated-runtime.md (B5).

**The result:**
- **Correctness.** One boot ran `-e`, a program on stdin, the port's smoke.rb (GC, raise/rescue, floats, a file
  written and read back, a directory listing) and five of mruby's own benchmarks.
  - Each stdout's sha256 equals the x86 gcc build's: 53c234e5e8472b6a, 5476dba1f4bd59f1, 791d0649e254c15e and
    8d1539bc79e2b630.
  - Each step's allocation count equals QEMU's.
  - Images: mruby.dom a7ac283d7050a5d8; firmware 7d9f274ffd11; controls b0-hello db4385ff and b5-hello 0042544c.
- **Wall time on the board,** in seconds, from Time.now inside the domain; sizes reduced for the board:

  | benchmark | size | board s |
  |---|---|---|
  | mandel_term | as shipped | 138.18 |
  | fib | 24 | 45.52 |
  | so_lists | 3 x 1000 | 2.46 |
  | so_mandelbrot | 32 | 30.67 |
  | ao_render | 8 x 8, 4 AO samples | 81.99 |

  Per launch: 45.5 s cold (`p 1+1`) and 24.6 s cached (the stdin step). Board / QEMU host time is 6.4-7.6 per benchmark.
- **Build:**
  - gp-captable, full LTO, `-O1`, soft-float `+m +a`; 2.0 MB code, 2,622 globals, a 64 MiB domain.
  - check-repr OK at all 193 placements under the full bounds scheme (pool carve); zero FP instructions in the image.
  - mruby's allocator on size classes (silicon-alloc.c). level0's first-fit list made the GC test take minutes.

**Scope, before quoting:**
- The unprotected baseline is B5n, below.
- The sizes are the board's, not the benchmarks' published ones.
- No per-object spatial claim: GC heap pages carry one capability for 1,024 objects. No temporal claim. R-55's
  isolation caveat applies to every domain on this bitstream.

### The baseline: native mruby on the same board (B5n, 2026-10-15, firmware 9e2cbbaf9ac4)
The same mruby, scripts and sizes as an ordinary Linux process on the same silicon. Built with the board's gcc 12.3
and glibc (rv64g lp64d hard-float), with the silicon build's gems and defines. Every stdout is byte-identical to x86
native. The domain's bench was repeated in the same boot: identical hash and allocation count, times within 0.11% of
B5's on four benchmarks and 0.9% on the 2.4 s so_lists.

| benchmark | domain s (mean of 2) | native -O2 s | native -O1 s | domain / -O2 | domain / -O1 |
|---|---|---|---|---|---|
| mandel_term | 138.20 | 90.85 | 109.75 | 1.52 | 1.26 |
| fib(24) | 45.51 | 29.92 | 36.53 | 1.52 | 1.25 |
| so_lists (3 x 1000) | 2.45 | 1.68 | 1.92 | 1.46 | 1.27 |
| so_mandelbrot (32) | 30.68 | 18.46 | 22.37 | 1.66 | 1.37 |
| ao_render (8) | 81.95 | 59.71 | 69.69 | 1.37 | 1.18 |
| total | 298.78 | 200.62 | 240.26 | 1.49 | 1.24 |

Launch: the domain takes 45.5 s for its first launch (`p 1+1`) and 24.6 s for the next, with the image cached
(the stdin step); native takes 3.6-3.9 s for `p 1+1`. The domain's split between
image, regions and interpreter start is not measured.

**Quote it as an upper bound.** These ratios are not the cost of capabilities alone. Besides the protection, the
domain differs in:
- soft-float against hard-float;
- clang/musl/full-LTO against gcc/glibc/dynamic;
- a size-class allocator against glibc malloc;
- delegated system calls.

ao_render, the FP-heaviest benchmark, has the smallest ratio.

## Sublet's child lifetimes run on silicon: CDERIVE / CREVOKE, MREV deepening, a supervised domain, and stale accesses trapping 25, each read exactly as simulated (caplifive_sublet_d93a8d66b, 2026-10-16)
The bitstream is capstone-ariane capstone-sublet d93a8d66b: the FP tree plus the capability word
`{revnode_id 30 | perm 4 | cap_type 3 | bounds 27}`, CDERIVE (0x51) and CREVOKE (0x52), the node parent link, MREV
deepening, and CREVOKE in R-45's commit flush.
- sha256 89ba6d816c23b1115585ff6bcc2d5ceeb4523967731a84baf4f8955256077430, routed WNS -15.856.
- Flashed 2026-10-15 23:54 on the lead's word, and read back.
- Every arm below is a bare M-mode JTAG image: no monitor and no Linux. Each ran on its own power cycle, with
  control-call-retpc reading its 8 values identically. The pre-registrations are on lane b0-silicon-runtime
  (7b36092c8d3e) and in tests/rtl-smoke/sublet-bare-2026-10-15/PREREG.md.

**Timing control.** The S-16 set reads 18 arms and 98 readings, identical to caplifive_fpb_afcd19bea's. R-51 reads
0x1c 0x1c and 0 0x1c 0x1c; s10b reads 8 1. Both are identical to FP.

**The Sublet arms.** Every reading equals the RTL simulation's vector by position. Images are given by sha256/16.

| arm | image | SR | what it shows on silicon |
|---|---|---|---|
| sublet-derive-kill | 6b6eb589929a2d90 | 19 | A child is minted with perm 0xe (RW+MANAGE) over [buf+256, buf+768), and stores and loads through it. Refusals read 29 (not a direct child), 27 (no MANAGE), 29 (size 0, window outside the parent). Loads through a killed child and grandchild trap 25. A CINCOFFSET copy shares the node. Freed slots are reused. A LINEAR parent reads 26, and a capability as the size reads 24. |
| sublet-split-shares-node | 029dff8faf069d6e | 7 | A non-linear SPLIT keeps its node. Both halves die with one CREVOKE (25, 25). |
| sublet-mrev-orphan | 22989ae01b40f4dc | 8 | MREV deepens its subtree. The would-be orphan reads 25 at #6 and #8, where a tree without deepening reads 0. |
| sup-sublet | d7b3e3f811aa582d | 26 | CDERIVE and CREVOKE inside a supervised domain. Arm 0 returns, with 0x77 / 0xe / 0x5a5a stored through the inherited LINEAR. Arms 1-4 escape with CSUPSTATUS 5 and CSUPCAUSE 25 / 27 / 29 / 26 at offset 0, with the stub left SEALED. mcause 0. |
| stale-access | c0c635e5acf09bfc | 9 | A data load and a data store through a revoked capability each trap 25, on three paths: a CREVOKE'd child, a LINEAR piece under a revoked MREV handle, and a killed child reloaded with LDC (the LDC itself does not fault). No stale store landed: the base reads 0x77. Exactly 6 traps. |

**The FP positive control** ran on afcd19bea before the flash.
- derive-kill printed SUPTEST BEGIN and SB1 and no reading: its first CDERIVE raises 2 there, and the handler loops
  between it and the following LCC (24). The RTL lane reproduced this in simulation.
- The pre-registered "0x2 at #1" was reasoned from the handler and never run on the FP tree; the corrected
  PREREG says so.
- The image reads nothing on FP and its full vector on Sublet.

**R1's revoke constant, FP against Sublet, on the same image** (s1-revoke-gap-2026-10-14).
- Revoke cycles at k = 1..4. FP is one run; Sublet is three.

  | arm | FP | Sublet run 1 / 2 / 3 |
  |---|---|---|
  | close (REVOKE right after MREV) | 58 33 49 73 | 58 33 45 71 / 58 33 45 71 / 58 33 45 71 |
  | far (~4,000 cycles later) | 66 33 45 71 | 69 33 45 71 / 66 33 45 77 / 67 33 45 71 |

- Outcome A, as pre-registered (PREREG.md, "Silicon predictions": close k = 1 never higher on Sublet, far equal at
  every k). Close k = 1 reads 58 on both bitstreams in all four runs, and the far arm agrees within the run-to-run
  spread. So the published 76 cycles at 2 nodes and 22.7 per node are predicted to hold on the Sublet bitstream.
  - The prediction also expected close k = 1 LOWER on Sublet, by FP's MREV drain. It reads equal because silicon shows
    no such drain.
  - What silicon does not show is the simulation's penalty for a revoke right behind an MREV: 150 cycles at
    S12_MEM_DELAY=12, against close 58 and far 66 on silicon (PREREG.md, "On the board").
  - The "+8" belongs to a different shape, r12-s1's ladder: the handle in a register, eight or more MREVs. This pair
    does not reproduce it and does not claim to explain it (PREREG.md, "Read before the board run"). This bullet
    first attributed the +8 to this pair (021adf5423af); corrected 2026-10-16.
- Silicon's run-to-run spread is up to 6 cycles on one reading (far k = 1: 66-69; far k = 4: 71-77). With FP read
  once, close k = 3 / 4 (45 / 71 on Sublet, 49 / 73 on FP) are not attributed to the bitstream.

**Scope, before quoting:**
- These are directed RTL tests run on silicon: they read the instructions' semantics, not an application.
- The application-level rows on this bitstream (Linux, SQLite, R1, the cell 6 pair for the sublet-runtime fix) are
  pre-registered (lane dfbe4f93d433) and recorded separately.
- CDERIVE rounds a child's bounds outward where physical QEMU refuses with 29 (ISSUES Q-15); no arm here
  reads that.

### The application rows on the same bitstream: Linux, SQLite, R1, the ladder and the sublet-runtime fix (2026-10-16 00:29-03:10)
Every row reads as pre-registered (lane dfbe4f93d433), each on its own cold boot. The firmwares, monitor and module are
the FP respin's (shared tree d04bd83 / df0e9a8 / 93440d5).
- **Linux:** boots, with k800 4 and s06agg 64.
- **Boot C+F:** every rung equal to the respin, r54-bounds 64.
- **R1** (R-43 a1, a3): `alloc=160 minted=191 revoked=160`; 12 wide points ok.
  - Both images, a1's `079b1f3a` and a3's `46f99c7b`, and a2's `1b7a04fe` below, predate the sublet-runtime fix
    (2026-10-16 23:20, `tests/rtl-smoke/r1-sublet-2026-10-16`), so their carves alias on this bitstream.
  - a1 and a3 were completion checks, and no figure here is cited from them.
  - a2's verdict below is the monitor's region ids and OVERLAP 0, carved outside the domain, so it does not depend on
    the domain's runtime.
  - R1's warm and cold figures on this bitstream are pre-registered on the fixed-runtime image `66764b0e` (same
    folder).
- **R-43's live sweeps:** 544 / 4352 / 17408.
- **The 17-rung ladder:** retval and instret identical to the respin's, cycles within 0.74%.
- **P1 cell 5:** `112006 38bb59fd`, 1,156,968,951 cycles.
- **Supervised SQLite (C5u, on the exact-regions monitor line):** 1,282 preemptions, four hashes correct, quiet
  overhead +0.70%.
- **The R-55 stale probe (a10):** refused with 25 at its recorded pc.
- **The sublet-runtime fix, as a matched pair of P1 cell 6 images** that differ only by sublet_split's SHRINK:
  - the fixed image completes with QEMU's hash and exact sublet counters (5568/37970/32569/37970/5401), CPI 3.756;
  - the unfixed image wedges with mcause 26 at `revoke` in sqlite3DbNNFreeNN, the R-55 signature the frozen image
    showed on the respin.
- Images: fixed 4bfe3b0ec8494385, unfixed b029b33c879495e9 (capstone-artifacts/c6-sublet-fix-2026-10-15).

QEMU's physical profile keeps exact SPLIT bases and cannot tell the two apart.

### CDERIVE / CREVOKE from a delegated application (B6, firmware 7a4ef23ad162, 2026-10-16)
b6-sublet.c (image d989874aa2ca0161) runs under Linux and the monitor and uses the runtime's capstone_cap_derive /
capstone_cap_revoke_child on its malloc'd heap.
- A perm-7 block derives a group with perm 15 (MANAGE) over exactly [+0, +4096).
- The group derives a child over exactly [+256, +768); a store through the child reads back through the group.
- The child derives a grandchild [+256, +320).
- CREVOKE(group, child) reads the child and the grandchild invalid (0), the group valid, and the bytes still there.
- A fresh child over the same range works.
- rc 0, every reading as pre-registered (lane 2a91e97661b4, 0fa554ba6c3e), with the b0-hello and r54-bounds (64)
  controls in the same boot.
- QEMU (acbad0f7ec82) reads the same, except that its lcc validity stub reports the revoked children as 1.

### The monitor's region table under the full bounds scheme, fixed on silicon (R-55, 2026-10-16)
On a full-scheme bitstream, the FPGA monitor's carves rounded to decoded bounds. Nearly every carve then left an extra
fragment, and R-43 a2 filled the 96-slot region table at invocation 8 of 12 (the FP respin). The fix:
- a nominal-bounds table of 127 slots;
- remainders cut into exact pieces;
- Linux's region ended at 0xC0000000.
It is landed on capstone-bootstrap: capstone-sbi 234ee66, caplifive-opensbi 3ab5655, caplifive-buildroot 549d686.

On caplifive_sublet_d93a8d66b:
- R-43 a2 completes all 12 invocations, with 60 of 60 R1 points ok and no RGNF, EXCT or EXCS.
- The replay of the board's own carve sequence reproduces every region id with OVERLAP 0, so no remainder's decoded
  bounds reach a carved domain.
- The same change on the supervised-call line runs supervised SQLite (C5u) and the process ABI with every B-series
  rung (boot P).

### Where a delegated application's launch goes (boot P, 2026-10-16)
capstone-exec's own launch ticks (rdtime at each stage; the board's timebase is 12.5 MHz) for mruby, a 2.9 MB image
in a 64 MiB domain:
- the first launch in a boot takes 35.1 s, of which domain creation is 22.9 s, mapping the regions 9.1 s and reading
  the image 2.4 s;
- a second launch takes 14.3 s, with domain creation 2.2 s and the regions still 9.2 s;
- b0-hello (a 128 KiB image in a 256 KiB domain) launches in 1.6 s.
So the cold penalty sits in domain creation, and the region cost scales with the domain's size. These are stage
boundaries in the launcher. What the monitor and the CMA do inside each stage is not split.

## The plain bug corpora of memcached, FFmpeg and tshark on silicon: every spatial defect caught, and every temporal one caught by per-object lifetimes and missed without them (caplifive_sublet_d93a8d66b, 2026-10-16)
This covers 72 case directories: 46 plain-heap (FFmpeg 13 is a duplicate of 02) and 26 plain-temporal.
- Each case was built for the silicon ABI (B0 pipeline, -O0, the pool carve) and run as a Linux-hosted domain through
  capstone-exec.
- The fixed run and the buggy run share one image.
- The arm's controls ran in the same boot.
- Pre-registered before each boot: the helper lane's per-case table (silicon-predictions/2026-10-16-plain, dev
  510126308bb6) and bug-corpora/silicon-runs/2026-10-16-plain (lane fa3806536fa7 and 0f1c5d7f7463).

| arm | heap | spatial (46) | temporal (26) | controls |
|---|---|---|---|---|
| silicon-lifetimes | level0, each object a CDERIVE child at its request size; free is CREVOKE | 46 CAUGHT at the labelled probe, cause 28 | 26 CAUGHT at the labelled probe, cause 25 | oob 28, uaf 25 at their probes; clean and subobj return |
| silicon-level0 | level0, per-object bounds only | 46 CAUGHT at the labelled probe, cause 28 | 26 MISSED (the defect reproduces) | oob 28 at its probe; uaf returns; clean and subobj return |

- **The fixed arm** of every case printed VERDICT FIXED and exited 0.
- **148 of 148 runs per boot ended by themselves.** A domain fault ends only its own capstone-exec, and the next run
  continues: the first deliberate faults through the process ABI on silicon.
- **The silicon-mimic QEMU** (capstone-qemu d35af47b163c, GP_FABRICATE=0) read every row the same, on the same images.
  Two cause codes differ:
  - spatial: QEMU reports 5 / 7, the RTL its own OUT_OF_BOUNDS, 28;
  - temporal: QEMU reports 24, because its ldc untags a revoked capability (ISSUES Q-11), and the RTL 25.

**Scope, before quoting:**
- These are the plain corpora. Their objects come from malloc, so per-object bounds catch every spatial crossing here.
  Every object is exact at its 16-byte placement under the full scheme (the prediction table's geometry).
- The sub-object (9) and nested (50) corpora are not in these rows.
- The lifetimes arm is level0 with a CDERIVE child per object. A request that is not exact at its placement would keep
  plain bounds and no lifetime; none in this corpus does.
- It is not the virtual profile's mallocng.

## FFmpeg's sub-object and buffer-pool corpora on silicon: field bounds catch 7 of 9 member crossings, and the pool's own lifetimes catch all 4 reuses (caplifive_sublet_d93a8d66b, 2026-10-16)
Five arms in one boot (05:51-06:46): firmware 37ae782f7718b018, the exact-regions supervised-call monitor, the
127-slot process-ABI module, 94 runs, each ended by itself.
- Pre-registered: bug-corpora/silicon-runs/2026-10-16-subobject-pool (lane 1ef381aaa812), from the silicon-mimic
  QEMU's reading of the same images.
- Results: RESULTS.md there.

| arm | heap and allocator | rows | controls |
|---|---|---|---|
| silicon-subobject | level0, plus field bounds (`-Xclang -fcapstone-subobject-bounds`) | sub-object 9: 7 CAUGHT 28 at the probe or a declared site, 04 and 06 MISSED | subobj CAUGHT 28 |
| silicon-level0 | level0, bounds only | sub-object 9: 9 MISSED | subobj, uaf return |
| silicon-lifetimes | level0 + per-object lifetimes | sub-object 9: 9 MISSED | uaf CAUGHT 25 |
| silicon-pool-stock | lifetimes heap, FFmpeg 9.0.1's AVBufferPool stock (patch 0001) | pool 4: 4 MISSED; control 90 completes | uaf CAUGHT 25 |
| silicon-pool-sublet | lifetimes heap, the pool with patch 0003 (each hand-out a CDERIVE child, CREVOKEd at release) | pool 4: **4 CAUGHT 25**; control 90 CAUGHT 25 | uaf CAUGHT 25 |

- **Every row and control is as pre-registered,** by outcome, cause and site, on the pre-registered image: 37 of 37
  rows and 20 of 20 controls.
- **The two field-bounds misses (04, 06)** have images byte-identical to the level0 arm's. Field bounds change nothing
  in them.
- **The pool arm** is the first application allocator on silicon whose CDERIVE nests inside the lifetimes heap:
  - the pool's child sits inside the entry's lifetime, which sits inside level0's object;
  - its catches are at `ff2_case_run`, a fault site the cases declared before any run, as on QEMU.

**Scope, before quoting:**
- Sub-object crossings stay inside one allocation, so per-object bounds and lifetimes miss them by construction.
  - Field bounds narrow a pointer to a member.
  - 04 and 06 cross in ways that no member bound sees.
- The pool cases are temporal: a returned entry is used through a stale reference. Stock FFmpeg reissues it, and patch
  0003 revokes the user's child at release.
- **These images need 88 MiB domains,** because the sub-object driver takes 64 MiB of payload up front. They launched
  without a CMA failure; one launch read 1.66 s.

## FFmpeg's carved corpus on silicon: bounding each carved region catches all 13 crossings, and the Sublet carve's lifetimes hold (caplifive_sublet_d93a8d66b, 2026-10-16)
Three arms in one boot (06:46-07:01): firmware 124238b7d5b41abd, set 2's line, 98 runs, each ended by itself.
- Pre-registered: bug-corpora/silicon-runs/2026-10-16-carved (lane e4f15d4b7a32).
- Results: RESULTS.md there.

| arm | carve | 13 cases | carve controls |
|---|---|---|---|
| silicon-level0 | upstream's pointer arithmetic | 13 MISSED | 99 completes |
| silicon-carve-bounds | `FFC_CARVE_BOUNDS`: SHRINK per region | **13 CAUGHT 28** at the probe | 99 CAUGHT 28 |
| silicon-carve-sublet | `FFC_SUBLET_CARVE`: a CDERIVE child per region, CREVOKE at a re-carve, over the lifetimes heap | **13 CAUGHT 28** at the probe | 99 CAUGHT 28; 98 (a re-carved region's old alias) CAUGHT 25 |

- **Every row and control is as pre-registered,** by outcome, cause and site, on the pre-registered image.
- **The predictions came from a silicon-mimic QEMU that rounds an inexact CDERIVE child as the RTL does:**
  capstone-qemu silicon/cderive-round ce1be0c642, `CAPSTONE_CDERIVE_ROUND=1`.
  - Its codec matches the RTL lane's bounds-model.py on 200,018 random triples.
  - The RTL compresses every capability result at writeback (ex_stage.sv:1515 / :1528 at d93a8d66b), so the rounding
    is immediate there too.
- **One inexact derive was read on the board.** Case 00's group over a 35,840-byte block: its regions sit 48 bytes
  below the case's arithmetic (`base_eq=0`), on silicon as on that QEMU, and the case reads as predicted anyway.

**Scope, before quoting:**
- The carved crossings stay inside one malloc'd block. A remedy is only possible at the carving code, which these two
  arms add, in the corpus's driver, not in FFmpeg.
- Every region here is at most 2,048 bytes, below the 4 KiB where the full scheme's bounds become inexact.

## memcached's nested allocators and FFmpeg's plane case on silicon: patch 0006 catches all five reuses at the stale read; plane bounds catch the plane crossing (caplifive_sublet_d93a8d66b, 2026-10-16)
Four arms in one boot (07:11-07:43): firmware 8c1a74aec8105d2d, the line of sets 2 and 3, 60 runs, each ended by
itself.
- Pre-registered: bug-corpora/silicon-runs/2026-10-16-nested (lane 02105a6f4c96).
- Results: RESULTS.md there.

| arm | rows |
|---|---|
| memcached-silicon-mc-stock (slabs.c / cache.c stock, lifetimes heap) | 00-07 MISSED; 08 CAUGHT 28 (declared site); control 90 completes |
| memcached-silicon-mc-sublet (patch 0006: every chunk and cache object a CDERIVE child, CREVOKEd at free) | **00-04 CAUGHT 25** at the stale read; 06-07 CAUGHT 28; 05 and 08 no reading; control 90 CAUGHT 25 |
| plane-silicon-level0 | MISSED |
| plane-silicon-carve-bounds | CAUGHT 28 at the probe |

- **Every outcome and site is as pre-registered.** One cause is not: 05's fixed run read 24, not the 25 predicted. The
  case's own sentinel byte overwrites the next item's `sublet_parent`, so CREVOKE gets a non-capability. RESULTS.md has
  the detail.
- **The level0 these images use places blocks of 4 KiB and up on their granule,** so a CDERIVE over them is exact and
  base == cursor. Patch 0006's arithmetic needs that. An inexact child keeps its cursor at the requested start while
  its base rounds down.

**Scope, before quoting:**
- memcached's 9 cases are 5 temporal (00-04) and 4 spatial (05-08).
- 05 has no reading on any Sublet build, virtual included.
- 08's buffer is a 16,400-byte child that rounds up 16 bytes at its granule: a predicted spatial difference on
  silicon, where the scan stops in the slack.

## wireshark's wmem corpus on silicon: patch 0001 catches all 23 (14 temporal, 9 spatial), stock wmem none (caplifive_sublet_d93a8d66b, 2026-10-16)
Two arms in one boot (07:43-08:26): firmware 6cbb3a4494fcdc73, the line of sets 2-4, 106 runs, each ended by itself.
- Pre-registered: bug-corpora/silicon-runs/2026-10-16-wmem (lane 8bb5542ed567).
- Results: RESULTS.md there.

| arm | 14 temporal | 9 spatial | controls (uaf-chunk / uaf-jumbo / bounds-chunk) |
|---|---|---|---|
| wmem as released, lifetimes heap | 14 MISSED | 9 MISSED | completes / CAUGHT 25 / completes |
| wmem with patch 0001 (every object a CDERIVE child of its block, CREVOKE at free and at the pool reset) | **14 CAUGHT 25** | **9 CAUGHT 28** | CAUGHT 25 / CAUGHT 25 / CAUGHT 28 |

- **Every row and control is as pre-registered,** by outcome, cause and site, on the pre-registered image: 26 of 26
  per arm.
- **The catches are at each case's labelled probe,** except the double free (22), which faults in its declared
  `wmem_block_sublet_free`.

**Scope, before quoting:**
- These cases are wmem's packet-pool defects: a reset ends every packet-scope object while the pool's first 2 MiB
  block stays allocated. So a malloc-level defence cannot see them, and the stock arm's 23 MISSED says so on silicon.
- The jumbo control faults on both arms because the jumbo is returned to `g_free`. That needs level0 to place a 2 MiB
  block on its granule (dev `06f0b29f0463`).
- Built with the port's Release flags (`-O3 -DNDEBUG`).

## The nested-lifetime controls on silicon: every permitted access completes, and only the stale reference faults (caplifive_sublet_d93a8d66b, 2026-10-16)
Six arms in one boot (08:26-08:52): firmware a43fcda381219db6, 63 runs, each ended by itself.
- Pre-registered: bug-corpora/silicon-runs/2026-10-16-lifetime-controls (lane 75ce44a1ceeb), from
  `docs/plans/2026-10-11-nested-lifetime-controls.md`'s registered prediction.
- Results: RESULTS.md there.

| port | patch | parent, sibling and successor runs | the successor's stale read: Sublet arm / stock arm |
|---|---|---|---|
| FFmpeg AVBufferPool (91-93) | 0003 | all complete on both arms | CAUGHT 25 / completes |
| memcached slabs (91-93) and cache.c (94-96) | 0006 | all complete on both arms (the Sublet arm also through the page's generation) | CAUGHT 25 (93, 96) / completes |
| wmem block (00-03) and block_fast (00-02) | 0001 | all complete on both arms | CAUGHT 25 / completes |

- **All 39 control runs are as pre-registered,** by outcome, cause and site, on the pre-registered image.
- **On silicon, these lifetime patches reject no permitted access.** They reject the stale reference only, at its
  labelled probe.

**Scope, before quoting:** three controls per allocator (block_fast has no sibling control), driven through each
allocator's API in the corpus's own builds. These show the absence of false positives on these shapes, not in general.

## mruby's benchmarks on the Sublet bitstream: the silicon ABI costs 1.25x native at the same -O1 and 1.50x against native -O2, both arms in one boot (caplifive_sublet_d93a8d66b, 2026-10-16)
The board campaign's benchmark 5 (`docs/plans/2026-10-16-board-campaign-all.md`). It is the B5 pair: mruby 4.0.0-rc2
as a capstone-exec domain (image a7ac283d7050a5d8) and as a native Linux process (gcc 12.3, glibc, -O2 and -O1), in
one boot.
- Pre-registered: `docs/plans/b0-silicon-delegated-runtime.md`, "B5 pair" (lane 1d9a1b9b5d5d).
- Firmware 2edb66370270cdab. Every stdout byte-identical to x86 native.

| benchmark | domain | native -O2 | native -O1 | domain / -O2 | domain / -O1 |
|---|---|---|---|---|---|
| mandel_term | 138.34 | 90.59 | 109.37 | 1.53 | 1.26 |
| fib(24) | 45.49 | 29.75 | 36.04 | 1.53 | 1.26 |
| so_lists (3 x 1000) | 2.46 | 1.67 | 1.93 | 1.47 | 1.28 |
| so_mandelbrot (32) | 30.67 | 18.36 | 22.24 | 1.67 | 1.38 |
| ao_render (8) | 81.89 | 59.42 | 69.60 | 1.38 | 1.18 |
| total | 298.85 | 199.79 | 239.16 | 1.50 | 1.25 |

Seconds, Time.now inside each process. The domain and -O2 are each the mean of two runs in the boot, which agree within
0.20% and 0.50%.

**Scope, before quoting:**
- The ratio is an UPPER BOUND on the cost of capabilities: the domain also differs in soft-float, clang/musl, full
  LTO, its size-class allocator and the delegation of every system call.
- The 2026-10-15 B5n boot read the same ratios on the FP bitstream (`caplifive_fpb_afcd19bea`). Both arms' times
  agree across the two bitstreams within 1.4%.
- Launch is excluded: 45 s for the domain's cold launch, against 4 s natively.

## PostgreSQL's c-repros on silicon: per-object bounds catch all five frontend defects at the function the case names (caplifive_sublet_d93a8d66b, 2026-10-16)
Two arms in one boot (16:33-16:41): firmware 1d2bbbf37f63f435, 28 runs, each ended by itself.
- Pre-registered: bug-corpora/silicon-runs/2026-10-16-postgres-c (lane 61f0433d704c).
- Results: RESULTS.md there.

| arm | 5 cases | 5 negative controls |
|---|---|---|
| level0, per-object bounds | 5 CAUGHT 28: 3 at the function the case names, 2 at a declared site | complete |
| level0 + per-object lifetimes | 5 CAUGHT 28, at the same sites | complete |

- Every row and control is as pre-registered, by outcome, cause and site, on the pre-registered image.
- The cases drive PostgreSQL 17.5's real upstream functions (libpq, pg_dump, ecpg, saslprep, the tar streamer),
  compiled from the pin.

**Scope:** these are the PostgreSQL corpus's malloc-backed cases. Its server-level (`sql-repros`) and
memory-context (`mmgr-repros`) corpora are separate.

## PostgreSQL's memory-context corpus on silicon: patch 0003 catches all five use-after-frees and double frees, stock managers none (caplifive_sublet_d93a8d66b, 2026-10-16)
Two arms in one boot (16:41-16:53): firmware 9dc96b2345000482, 30 runs, each ended by itself.
- Pre-registered: bug-corpora/silicon-runs/2026-10-16-postgres-mmgr (lane a13fe2ed2cbd).
- Results: RESULTS.md there.

| arm | 5 cases | 5 negative controls | corpus control |
|---|---|---|---|
| stock managers (patches 0001 + 0002) | 5 complete, the stale access unseen | complete | completes |
| Sublet managers (+ patch 0003: chunks CDERIVE children, CREVOKEd at pfree and context death) | 5 CAUGHT 25: 4 at pg_probe, the double free in GetMemoryChunkMethodID (declared) | complete | CAUGHT 25 |

- 21 of 22 rows are as pre-registered, by outcome, cause and site, on the pre-registered image.
- The exception is case 00's site, which RESULTS.md attributes from the disassembly. QEMU faulted at the pointer
  arithmetic on the untagged child. Silicon keeps the revoked child tagged (ISSUES Q-11), so it faults at the first read
  through it, the case's other declared site.
- The managers are PostgreSQL 17.0's own aset, mcxt, generation, slab and bump.

## The SQLite 3.22.0 engine-repros control arm on the Sublet bitstream: every cell as on the emulator and as on R-43 v2, with the corrected input (caplifive_sublet_d93a8d66b, 2026-10-16)
Three boots on the classic line (firmware 5db66334e5404751, 662157e243dc2c77, c6cde9ac856624d5).
- Folder: `tests/rtl-smoke/repro322-silicon-2026-10-16/`. Pre-registered at lane 423d3a56d0bb (boots 1-2) and
  40256f289171 (boot 3). RESULTS.md and `results/` there.
- It repeats the 2026-10-01 section above on the new bitstream. The images are rebuilt from the adapted input that
  carries the sorter's 16-byte alignment (7fc92e19).

| | cells | silicon |
|---|---|---|
| returning | base322, wschema, blobwrite, mem5design, blobclose, jsonstatic, jsonroot | every one returned, its output identical to the emulator's line for line |
| FAULT | backupattach, detachtrig | wedged, mcause 24, each at the emulator's instruction (`sqlite3BtreeUpdateMeta+0x48`, `sqlite3DropTriggerPtr+0x154`), tval 0 |
| boot 3 | blobclose03 (corpus case 03), the corpus's uaf-mem5 and bounds-mem5 controls, the review branch's case 02 | every one returned, as on the emulator |

- Both FAULT cells are null-pointer faults of the unprotected control arm, not detections.
- The refusal record read EMPTY at both wedges. It was not readable in boot 3, which had no wedge.
- Lookaside is off in these images (`sqlite3Config` szLookaside 0, nLookaside 0), and memsys5's heap is 256 KiB.

## CPython's pymalloc corpus on silicon: patch 0003 refuses all twenty use-after-frees at the stale load, pymalloc as released none (caplifive_sublet_d93a8d66b, 2026-10-16)
Two arms in one boot (18:11-18:54): firmware 5049ca43f7595b41, 50 runs, each ended by itself.
- Pre-registered: bug-corpora/silicon-runs/2026-10-16-pymalloc (lane 9aa15f58c846).
- Results: RESULTS.md there.

| arm | 20 cases | corpus control (a freed block read through the probe) |
|---|---|---|
| pymalloc as released (patches 0001 + 0002) | 20 complete, every stale access unseen | completes |
| + patch 0003 (every block a CDERIVE child of its arena, CREVOKEd when taken back) | 20 CAUGHT 25 at `read_probe` | CAUGHT 25 at `read_probe` |

- 42 of 42 rows are as pre-registered, by outcome, cause and site, on the pre-registered image.
- The cases are the corpus's twenty CPython 3.13.7 defects. Each is the port's replay around CPython's own
  `Objects/obmalloc.c`, in 128 MiB domains.
- The emulator reads 24 for each refusal and silicon reads 25 (ISSUES Q-11).

## mruby's release-differential corpus on silicon, bounds only: per-object bounds refuse all five spatial defects (28), the temporal ones manifest as on the emulator (caplifive_sublet_d93a8d66b, 2026-10-16)
One boot (18:55-19:36): firmware 6bf139245abaabc1, 25 runs. B5's interpreter mruby.dom a7ac283d7050a5d8 runs each case's
upstream regression test.
- Pre-registered: bug-corpora/silicon-runs/2026-10-16-mruby-bounds (lane 13f97a853606, 3bff031359fd).
- Results: RESULTS.md there.

| class | cases | silicon |
|---|---|---|
| spatial | 12-16 | 5 CAUGHT 28 at the overflowing access |
| temporal | 01-04, 06-10 | 01, 02, 07: CAUGHT 24 at a null/integer pointer; 06: CAUGHT 28; 03, 04, 08, 10: wrong answer; 09: silent |
| spatial + temporal | 17 | CAUGHT 24 |
| null dereference, type confusion | 18-22 | CAUGHT 24 |

- 21 of 21 rows as pre-registered by outcome, cause and site, with the port's smoke.rb control completing.
- The arm revokes nothing, so its temporal rows are not detections. The five spatial rows are.
- QEMU's 5 / 7 read 28 and its 24 reads 24. This is the first no-revocation arm, and its reading is consistent with the
  earlier sets' 24 -> 25 being Q-11's revoked-capability case only.
- Every faulting case outlived the corpus rung's 120 s watchdog after printing its fault line, which no earlier set
  showed. Not explained here.

## Two capability/native pairs already measured on the Sublet bitstream by its acceptance boots, recorded here (caplifive_sublet_d93a8d66b, 2026-10-16 01:31-01:53)
The Sublet acceptance (Linux half, dev d5fe0b4092f7) ran both pairs below on the classic line (d04bd83 / df0e9a8 /
93440d5) and reported only their capability halves. Each pair ran in one boot.

**P1 cell 5 beside the native -O2 baseline** (boot sw8x-b80s-s10-p1o2-c5, firmware 58cea02e55e5b7d7, 01:43-01:53):
- the images are cell 5 `5f4b44257c933477` (memsys5 + lookaside 1200,40, 2 MiB heap, -O2) and the native -O2
  `speedtest1_baseline` `9a80c1cd2a576ed2`, with the relinked k800 `589ceee3853c6092` and host `2c9e82d101b48160`;
- k800 returned 4 twice, both arms read `112006 38bb59fd`, lookasides 25,010 and 25,122, and there was one boot banner.

| arm | cycles | CPI against its QEMU count |
|---|---:|---:|
| cell 5, `--size 1 --stats` | 1,156,968,951 | 3.498 (330,731,081) |
| native -O2, `warm --size 1 --stats` | 856,160,837 | 3.557 (240,714,705) |

**cell 5 / native -O2 = 1.3513.**
- The same images read 1.3510 on R-42 (boot p1o2-c5, 2026-09-29).
- The native arm reproduces across the two bitstreams within 0.005 % (856,120,199 then).
- **Corrected the same day.** This section first said P1's cell 6 "still needs an -O2 build carrying the
  sublet-runtime fix". It does not.
  - The acceptance's "fixed" cell 6 `4bfe3b0ec8494385`, the c6pair boot, is that build. Its disassembly is identical to
    an -O2 rebuild with the fix (612b3ec514c0, lane HEAD), and its `CPDOMREQ` (data 0x135de0, stack 0x100000) equals P1's
    own cell 6 `df484d98b489aeab`.
  - The "-O1" in that boot's log is the driver's label text, not the image's level.
  - It read 1,292,584,693 cycles here (CPI 3.756 against its QEMU 344,110,502).
  - What is missing is a native beside it in one boot. It needs its own boot, because both cells enter at 0x10000.

**The 17-rung ladder at K = 0, both halves** (boot s10, 01:31-01:42): the capability half, then the bare-metal sweep.
- Paired by `ladder-revival-2026-09-22/pair-halves.py`, unchanged. The control passes all three gates: instruction
  ratio 1.00002, baseline CPI 1.2000, a 15/15 floor.
- 17 admissible rows, cycle ratios 0.981× (`beebs_cover`) to 2.227× (`beebs_insertsort`).
- Records: `tests/rtl-smoke/ladder-sublet-2026-10-16/results/K0-s10.*`.
- This is one layout draw. Layouts K = 1..3 are pre-registered there (lane bc200ac88bd3), for the median over
  K = 0..3.

## H1 calibration on the Sublet bitstream: the instrument reads as on R-43 v2, and REVOKE reads 12-53 % lower, also on a fixed-runtime image (caplifive_sublet_d93a8d66b, 2026-10-16/17)
Three cold boots (h1s16r1-r3, 19:36-20:17), each running `h1-v2-calibration.txt` on the 2026-09-29 image
da9c54e578845735. Folder: `tests/rtl-smoke/h1-sublet-2026-10-16/` (pre-registered at lane 21e38145c053; RESULTS.md and
`results/`).
- **As on R-43 v2, in every boot:**
  - latency 9 / 9 / 40 / 48 / 48 cycles per load at 4 KiB-1 MiB;
  - the timer `cyc_cyc=2 ret_ret=1`;
  - the nodes regression nd = 2n with ok=1 bad=0;
  - the linear types 7,1,7,7,7,1,7,1,0,1,0,1.
- **One pre-registered threshold exceeded:** boot 3's 64 KiB traversals spread 0.117 cycles per load (limit 0.1). The
  value stays 40.
- **REVOKE:**
  - 71 / 145 / 608-634 / 2,336-2,370 / 9,354-9,692 cycles at n = 1 / 4 / 16 / 64 / 256, against 144-146 / 193 /
    722-725 / 2,873-2,897 / 11,106-11,293 on v2;
  - about 18.5 cycles per destroyed node at n = 256, against 22.0;
  - the fixed part halves.

> **RETRACTED (2026-10-16 23:10): the attribution of this drop to the bitstream.**
> - **The image predates the fix.** H1's image `da9c54e578845735` was built on 2026-09-29, before the sublet-runtime fix
>   a07a11194fa0. It contains no SHRINK, the instruction that fix adds to `sublet_split`; fixed builds of the same
>   runtime carry four.
> - **So its carves are wrong here.** Its `sublet_split` gives the lower piece its parent's decoded start, and under
>   this bitstream's full bounds scheme that rounds below the nominal base (ISSUES R-55, the runtime half).
> - **A sibling image showed it.** `1b7a04fe237e1580`, same harness and vintage, faulted at M2's first chase on this
>   bitstream (boot m2s16-b1): mcause 6 storing to address 1, the address the carves' aliasing predicts.
> - **What is withdrawn:** "revocation is cheaper on this bitstream". The REVOKE figures below are readings of this
>   image on this bitstream, and they stand as readings; the drop's attribution waits for a fixed-runtime image.
> - **What stays, as readings of the same image:** latency, timer, node counts and linear types.
>
> **RESOLVED (2026-10-17 02:53) by the fixed-runtime test (`tests/rtl-smoke/h1f-sublet-2026-10-16`):** three boots of a
> rebuild carrying the fix (66764b0e, 14 SHRINK) read the same drop. At n >= 16 it reads 0.84-0.86 of v2, against the old
> image's 0.82-0.86; the fixed part (n = 1) reads 0.47. So the drop is a property of this bitstream and its classic-line
> monitor, not of the image's runtime. Whether the bitstream or the monitor (93440d5 against 2dcd3a5) causes it is
> still open.

## S1 on the Sublet bitstream: SQLite's use-after-free refused at the access, as on R-43 v2 (caplifive_sublet_d93a8d66b, 2026-10-16)
Three boots (s1sql-b1s16-b3s16, 20:17-21:40) on the classic line. They repeat "S1 on R-43 v2" with images rebuilt on
dev's port and runtime, which carry the sublet-runtime fix:
- memsys5, unprotected: `41f9b021371b4b66` at 0x810000;
- Sublet: `445d93b331cd3ba2` at 0xc10000.
Folder: `tests/rtl-smoke/s1-sqlite-silicon-2026-10-16/` (pre-registered at lane 930bd30d1060; RESULTS.md and
`results/`).

**Every pre-registered reading holds, in every boot:**
- k800 returned 4.
- The six memsys5 cells and the three returning Sublet cells printed the emulator's markers. memsys5 reads the
  freed lookaside slot and the freed 4,096 B block, and the byte past a 128 B block.
- **The Sublet cells:**
  - p1, the lookaside slot after `sqlite3_finalize`: **cause 25** at the probe's `lbu` (+0x1e46c), record LATCHED,
    hit-dead;
  - p2, the 4,096 B block after `sqlite3_free`: **cause 25** at its `lbu` (+0x1df18), record LATCHED, hit-dead;
  - p6, the byte past a 128 B block: **cause 28** at its `lbu` (+0x1e9b0), record EMPTY.
- The emulator reads 24 for p1 and p2, because it untags a revoked capability (Q-11), and 5 for p6, as pre-registered.

**The refusal ids**, recorded and not attributed to the probe (ten invocations ran first), read as generation
id[29:16] and index id[15:0]:
- boot 1: generation 1 at index 386;
- boot 2: generation 3 at index 226.

**Limits, as on R-43 v2:**
- the fault cells are N = 1;
- before-reuse only;
- the survivors ran before the fault.

## The 17-rung ladder over layouts K = 0..3 on the Sublet bitstream: median 1.160×, as phase 10, geometric mean 1.313× (caplifive_sublet_d93a8d66b, 2026-10-16)
Boot s10 for K = 0, then s16cap-K1..K3 with their bare sweeps (21:40-22:15). These repeat phase 10's layout-randomised
table (`-DLADDER_PAD=K` in both halves). Folder: `tests/rtl-smoke/ladder-sublet-2026-10-16/` (K = 1..3 pre-registered
at lane bc200ac88bd3; `results/`).
- **As pre-registered at every K:**
  - capability half 17/17 correct, every instret equal to K = 0's;
  - bare half every rung 15/15, with instret and retval as the capability half's;
  - `pair-halves.py`'s control gates pass, with 17 admissible rows.
- **The median over K = 0..3, over the 15 kernels:** 0.991× (`beebs_cover`) to 2.270× (`beebs_insertsort`), median
  **1.160×**, geometric mean **1.313×**.
- **Against phase 10:** on 054cea69b it read 0.990×-2.154×, 1.160× and 1.299×, reproduced exactly from its record by
  the same tool.
  - 12 kernel medians agree to within 0.6 %.
  - `coremark_matrix` (1.460 → 1.567) and `beebs_insertsort` (2.154 → 2.270) are the only two rungs whose capability
    build moved since then (instret 31,560 → 31,803 and 962 → 971). This run cannot split build from silicon there.
  - `beebs_janne` (1.993 → 2.072, identical instructions) is inside its 13.2 % boot-to-boot band (phase 11).
- **Layout bands:** `beebs_janne` 7.7 %, `beebs_bs` 5.7 %, `beebs_insertsort` 4.7 %; every other kernel 1.4 % or less.
- Table: `results/K0-3.summary.txt`.

## SQLLogicTest on the Sublet bitstream: all seven files identical to native, 10,809 records (caplifive_sublet_d93a8d66b, 2026-10-16/17)
One file per boot (23:16-02:12). Each boot runs the relinked k800 first, then the SQLite domain, on the classic line.
The images were rebuilt with dev147 and validated under QEMU against a native baseline rebuilt from the same tree.
Folder: `tests/rtl-smoke/slt-sublet-2026-10-16/` (pre-registered at lane 0d68d03ea85c; RESULTS.md and `results/`).
- **All seven files match native on silicon, k800 4 in every boot:**
  - negctl and aggfunc reproduce their deliberate failures exactly, 2 + 5 plus one parse error and 1 + 10;
  - select1 and select2: 1,000 queries each;
  - select3: 3,320;
  - select4: 2,648 queries plus 184 skipped for size;
  - select5: 732 queries and 704 statements.
- **Against §7c (`caplifive_s12fix_5097eb166`):** the same verdict on every file, with two differences in the inputs.
  - The negative control gained two arms (23 records), and select4 now compares the 31 empty results §7c's runner
    skipped. Both come from the 2026-09-30 runner fix.
  - Three region/heap classes run with reduced stacks (1,507,328 / 458,752 B), because today's code no longer fits the
    order-10 allocation beside the old ones.
- select4 ran 4,621 s, against about 78 min on s12fix. That is a correctness run, not a timing.

## H1 on a fixed-runtime image: the REVOKE drop holds, so it is the Sublet bitstream's or its monitor's (caplifive_sublet_d93a8d66b, 2026-10-17)
Three cold boots (h1fs16r1-r3, 02:12-02:53) of H1's list on `66764b0e62075e57`: the R1 harness rebuilt from the lane
with the sublet-runtime fix (14 SHRINK words), the defaults and 0x410000. Folder: `tests/rtl-smoke/h1f-sublet-2026-10-16/`
(pre-registered at lane 3e021fae4070 with both outcomes written down; RESULTS.md and `results/`).
- **Every instrument reading as R-43 v2 in all three boots:** latency 9/9/40/48/48, the timer 2/2/1, nd = 2n ok=1,
  the linear types, k800 4 twice.
- **REVOKE at n = 1/4/16/64/256:** 64-92 / 145-183 / 616-652 / 2,399-2,437 / 9,432-9,523 cycles.
  - That is outcome (b), the old image's drop: 0.84-0.86 of v2 at n >= 16 and 0.47 at n = 1.
  - It is not outcome (a), v2's values.
- **So the retraction of H1's attribution (783fb0f93f7e) is resolved:** the drop is not the unfixed carve.
- **Bitstream or monitor** (93440d5 against v2's 2dcd3a5) is still open.

## P1 cells 5 and 6 beside the native -O2 baseline on the Sublet bitstream: cell 6 / native 1.509, cell 5 / native 1.418 (caplifive_sublet_d93a8d66b, 2026-10-17)
Two cold boots (p1s16b-c5, p1s16b-c6, 02:55-03:22) on the classic line. Each runs one cell and the native -O2 warm
baseline `9a80c1cd2a576ed2` between two k800 controls. Folder: `tests/rtl-smoke/p1-sublet-2026-10-16/`
(pre-registered at lane 83ce50f019b4, amended at 5131d25ce2eb; RESULTS.md and `results/`).
- **Every identity reading as pre-registered:** k800 4 twice, `112006 38bb59fd` on every arm, HEAP DROPPED 0,
  lookasides 25,010 / 25,122, and cell 6's sublet line 5568/37970/32569/37970/5401.

| arm | image | cycles | CPI against QEMU |
|---|---|---:|---:|
| cell 5 (memsys5 + lookaside, 2 MiB) | `21f4b2659074511c` | 1,213,784,631 | 3.636 |
| cell 6 (the Sublet port, fixed runtime) | `4bfe3b0ec8494385` | 1,292,707,481 | 3.757 |
| native -O2 warm (the two boots) | `9a80c1cd2a576ed2` | 856,244,108 / 856,627,547 | 3.557 / 3.559 |

- **cell 6 / native = 1.5091** (pre-registered ≈ 1.510). The cell reads within 0.01 % of the same image's c6pair
  boot (2026-10-16).
- **cell 5 / native = 1.4176**, against the pre-registered ≈ 1.364. Today's cell 5 is a new build: same geometry,
  different code, from dev's tree and dev147. It runs at CPI 3.636, where the 09-30 image `5f4b44257c933477` ran at
  3.498. The earlier 1.3513 is that image's ratio.
- **cell 6 / cell 5 = 1.065** across the boots, 1.0645 normalised by each boot's own native.
- **The board's idle MemFree** is 940,924 / 941,680 kB after Linux and 938,032 / 934,332 kB at the end of the boot.
  This is the virtual-profile plan's memory figure.
- **Not established:** N = 1 per cell, at size 1; why the new cell 5 build runs at a higher CPI.

## M2's dependent chase on the Sublet bitstream: S/P rises to 1.66 from N = 256, where r30r31 read 1.0000 (caplifive_sublet_d93a8d66b, 2026-10-17)
Eight cold boots (m2f16-01 to -08, 03:22-05:08) on the classic line, with the fixed-runtime R1 harness `66764b0e`.
The September image mis-carves on this bitstream (R-55, the runtime half). Folder: `tests/rtl-smoke/m2-sublet-2026-10-16/`
(pre-registered at lane 7fc8751dc0e5, amended before the boots; RESULTS.md and `results/`).
- **Every check holds:** 225 of 225 points with the emulator's checksum, every cold traversal ok, minted D/P 6 and S
  2N+4, k800 4 twice in every boot, and no refusal.

| N | D | P | S | S/P |
|---:|---:|---:|---:|---:|
| 16 | 10.00 | 18.00 | 18.00 | 1.0000 |
| 64 | 10.00 | 18.00 | 18.00 | 1.0000 |
| 256 | 10.00 | 18.00 | 29.95 | 1.6639 |
| 1024 | 41.81 | 61.38 | 99.10 | 1.6144 |
| 4096 | 49.25 | 88.45 | 123.52 | 1.3964 |

Cycles per access, the median of 15 runs.
- **D and P equal r30r31's §7y to 0.05 cycles** (41.84 / 49.25 and 61.37 / 88.45 there). S/P was 1.0000-1.0003 there.
- **So the pre-registered outcome is (a):** an access through a record capability costs S about 12 cycles more at
  N = 256, and 35-38 more at N ≥ 1024.
- **The rise starts between 132 and 516 live nodes.** That is the LSU's revocation validity cache: 64 sets × 4
  ways = 256 ids, indexed by the id's low 6 bits (capstone-ariane d93a8d66b `core/load_store_unit.sv:258-260`).
  The pre-registration had assumed §7t's 2,048. A hit costs nothing, so S equals P up to N = 64. Per the RTL lane,
  a miss is the rev-node probe (R-43's query-on-miss).
- **Not established:** the knee's exact position, and how the surcharge at N ≥ 1024 splits between the probe and
  the D-cache misses of the node records.

## R1 warm and cold on the Sublet bitstream: node-proportional as on 054cea69b, 21.6 % cheaper per node warm, and the cold constant ends 1.9 % below (caplifive_sublet_d93a8d66b, 2026-10-17)
Fifteen warm boots (r1wf16-01 to -15, 90 invocations, 420 records) and five cold boots (r1cf16r1 to r5, 60 records).
- They ran on the classic line (buildroot d04bd83, monitor 93440d5, as each boot logs them) with the fixed-runtime R1
  harness `66764b0e62075e57`, verified per boot from the boot's own payload. The September images mis-carve
  on this bitstream (R-55, the runtime half).
- The folder is `tests/rtl-smoke/r1-sublet-2026-10-16/`. It was pre-registered at lane f0613167b4b8 and amended four
  times before these boots, the last at f8b4bfde7f6a; RESULTS.md is there.
- The fits are the 054cea69b campaigns' own `analyze.py`, unchanged.

**Every check holds:**
- k800 read 4 twice in all 20 boots;
- every invocation printed its `R1 end` line and `released pool rc=1`;
- all 480 records read `ok=1 bad=0`;
- no refusal.

| warm | this bitstream | 054cea69b |
|---|---|---|
| REVOKE per affected node, shared | **17.97**, R² 0.99977 | 22.91 |
| REVOKE per affected node, combined | **15.37**, R² 0.99979 | 15.92 |
| bookkeeping per node, shared / combined | 28.76 / 28.59 | 28.54 / 28.79 |
| bytes, heap, object size | no dependence (R² 0.007 / 0.007 / 0.044) | no dependence |
| delegation depth, node count 47 at every level | no trend (R² 0.35 / 0.23); chain 1 is always the first point, and the first point reads 0.79-1.23x the rest on every axis | shared -0.73 (R² 0.003), combined -5.63 (R² 0.18) |
| fill against bytes, the positive control | 1.8125 cycles/byte, R² 0.9999999983 | 1.8125 |
| repeatability, median / max spread | 1.5 % / 25.4 % | 7.8 % / 39.5 % |

**Cold, cycles per destroyed node (median of 5):**

| `nd` | 64 | 512 | 1,024 | 2,048 | 4,096 | 8,192 | 16,384 |
|---|---:|---:|---:|---:|---:|---:|---:|
| this bitstream | **14.84** | 17.00 | 19.01 | 22.74 | 25.79 | 27.06 | **27.62** |
| 054cea69b | 19.66 | 22.05 | 23.62 | 25.09 | 27.74 | 28.14 | 28.15 |

**What changed:**
- **The warm end is about a quarter cheaper; the cold end is nearly unchanged (-1.9 % at 16,384).**
  - It reads -22 % at nd = 256 and 512.
  - At nd = 64, -24.5 %, but that is the invocation's first point, which carries extra first-point timing.
  - H1's REVOKE drop on the same image reads the same way.
- **Cold over warm is 1.86x**, against 1.43x.
- **The approach is still a ramp:** the largest interval holds 16.1 % of the rise, at nd = 1,536, below the
  2,048-node capacity.
- **It has not saturated by 16,384:** the top two rungs are 2.1 % apart, against 0.034 %.

**Not established:**
- why the warm end moved: the bitstream (the node record's parent link, R-45's flush), the monitor (93440d5 against
  2dcd3a5) and the image all differ;
- where the cold constant saturates;
- depth apart from the first-point effect, which needs a reversed-order boot;
- timing closure.

## M1 on the Sublet bitstream: all four conditions as on R-43 v2, on the fixed-runtime images (caplifive_sublet_d93a8d66b, 2026-10-17)
Five boots on the classic line (buildroot d04bd83, monitor 93440d5) with `REFUSAL_RECORD=1`, on rebuilds that carry the
sublet-runtime fix. The 2026-10-01 images mis-carve here (R-55, the runtime half). Folder:
`tests/rtl-smoke/m1-sublet-2026-10-16/`, pre-registered at lane 0f3a221c015a, corrected at a69e5fe5bfdc and amended before any boot at 4f130895e813; RESULTS.md
is there.

| condition | reading |
|---|---|
| permitted reuse | drop and ring reach 10C (`alloc=655320`) against the 65,532-index pool, in every boot that runs them, with no exhaustion |
| accounting | `minted − revoked = 31` on every snapshot (318 in m1s16f-1, 201 in m1s16f-5, 539 in each probe boot) |
| stale operations | after all four Design arms, ONE stale access per boot is refused at the probe's own instruction with cause 25: READ age 0 at image+0x4938, WRITE age 0 at image+0x499c, READ age 2 (below). The same instructions through live aliases succeed earlier in each boot, and the refusal record reads LATCHED |
| pressure | `stop=buffer alloc=43297`; release enters phase 2 at 43,290 and ends at 51,948 |

**Cost against v2**, reported, not predicted, per operation: the median over an arm's snapshots.

| arm | take, this run | take, v2 | give, this run | give, v2 |
|---|---|---|---|---|
| drop | 94.347 | 72.029 | 106.046 | 107.057 |
| pressure | 88.000 | 72.010 | 75.053 | 75.066 |

- **Take rose 16 to 22 cycles; give is unchanged to about 1 cycle.**
- **The image changed:** the fixed runtime's `sublet_split` SHRINK and cursor-based take. The bitstream changed too.
- These boots do not separate the two.

**Observed, not predicted:** the age-2 row's latched refusal sits at generation 1,352, with index = head − 1 (257 / 258)
and serving = head − 16 (242). Those are R-43 v2's m1v2s-4 relations and generation, with a different B.

**Not established:** the take rise's attribution; the turnover witness (deferred: this bitstream's node ids are not
modelled); N = 1 per row.

## C-81 and the silicon corpus verdicts: no in-scope reading depends on a tag-dropping inline copy (the silicon half, 2026-10-17)

**The defect (ISSUES C-81).** A constant-size copy whose alignment the compiler cannot prove is expanded inline into
scalar chunks, and a scalar chunk never carries a capability's tag. So a copied capability arrives with its address
and tag 0, and its next use reads cause 24. The silicon corpus images were built with `-ffreestanding -fno-builtin`, so
explicit `memcpy` calls go to the runtime's copy. What C-81 can still reach is `__builtin_memcpy` and the copies the
compiler synthesises.

**The instrument** (`capstone/tests/rtl-smoke/c81-silicon-exposure-2026-10-17/`):
- Each verdict image is rebuilt twice, plain and as a compile-only twin with `-capstone-lower-memops-via-libcall`,
  which turns every inline mem* expansion into a call. The plain rebuild must reproduce the board image's sha256.
- The expansions are enumerated by the mem* references the twin gains, per function (`memcalls2.py`).
- Each scalar run the twin removes is judged by `granule-check.py`: are 16 contiguous bytes copied through registers
  loaded in the same run, the least a scalar copy needs to move a capability? It has a two-sided control.
- A shape scanner's plain-only runs are NOT an enumeration. It saw 2 of SQLite's 48 expansions; withdrawn as a method
  claim on dev 935196067e79.

| image | inline expansions the twin diverts | runs flagged | what they copy | verdicts touched |
|---|---:|---:|---|---|
| SQLite stock 02 / 05 (in scope, CAUGHT 24) | 48 / 47 | 1 each | `cacheEntryClear`'s `yColCache`, no pointer | none: both stand |
| set 1, memcached plain-heap (controls, heap-00) | 12 / 13 | 1 | `dl_round`'s signal record, no pointer | none: the rows are cause 28 |
| mruby (rows outside the totals) | 2,957 | 3 | the signal record, a six-`uint32_t` spawn action, an `mrb_value`'s type-tag half | none (below) |

- **SQLite 02/05:** over every scalar run in the image, not only the diverted ones, a strict object-copy check flags
  only `yColCache` and an 8-byte spill chain.
- **mruby:** for each of its nine cause-24 rows the faulting value is identified, and none is a tag-stripped
  capability:
  - 01, 07, 18-21 fault on a NULL base;
  - 02 is the VM's instruction fetch;
  - 17's value has bit 61 set;
  - 22's 0x7d8000 is the inline-packed symbol `:f0`.
  Eight of the nine are byte-identical on QEMU, which lays the domain out 0x34200000 higher.
  - Not excluded: a stripped tag elsewhere steering a different value to the fault. The twin cannot be run to test it:
    it faults in `memcpy` before any case code.
- **Sets 2-9 are not twinned:** none of their in-scope rows reads cause 24, the only reading C-81 can produce.
- **The 10-11 virtual record's SQLite 12/24** (cause 24, completing on v6): the record images and their SDK are gone,
  so C-81 cannot be tested there. Those two stay "differ, unexplained".

Evidence on dev: 7122c158e6c1 and 935196067e79 (SQLite, and the correction), 419fbf06bbc4 and 021568237f34 (set 1,
mruby), 16f9756828d6 (SQLite 12/24).

**Scope:** the silicon images only. The virtual-profile corpus images were built without `-fno-builtin`, so explicit
`memcpy` calls there are exposed too, and nothing here covers them.

## speedtest1 `main --size 100`, domain against native, on the Sublet bitstream: ratio 1.1835, as pre-registered (caplifive_sublet_d93a8d66b, 2026-10-17)

The board campaign's item 10, a repeat of §7p (sw73, ratio 1.1819, another bitstream). The set was rebuilt with §7p's
recipe: FULL=on, FLOAT=on, -O0, a 128 MiB region arena on the domain and a 128 MiB static heap natively, dev147
612b3ec514c0. Images: domain 2e839991ffd34e79, host 2af56927aaf907e9 (both byte-identical to §7p's), native
50bd00d74f63fd4c. Pre-registered before the boots on lane 816de2675b21; the folder is
`capstone/tests/rtl-smoke/st100-sublet-2026-10-16/`.

| boot | arm | hash | `SPEEDTEST1-CYCLES` | wall (`TOTAL`) |
|---|---|---|---:|---:|
| pre-boot, size 1 | native `warm` | `111130 1e792c9d` | 2,199,168,382 | 87.8 s |
| pre-boot, size 1 | domain | `111130 1e792c9d` | 2,674,009,545 | 106.8 s |
| pair, size 100 | native `warm` | `23674002 573a4409` | 336,762,395,125 | 13,469.7 s |
| pair, size 100 | domain | `23674002 573a4409` | 398,552,257,537 | 15,941.1 s |

- **Size-100 ratio 1.1835**, inside the pre-registered ~1.18 (band 1.14-1.24).
  - The absolutes are within 0.15 % of the predictions from sw73's cycles per instruction: 337.2 G and 398.6 G.
  - Both arms hash to the native oracle.
  - The domain reads `HEAP 134217728 DROPPED 0 RC 0`, with no NOMEM, share-trap or refusal; k800 reads 4 before and
    after.
- **Size-1 ratio 1.2159**, against the predicted ~1.22.
- **Recorded, not predicted:** the native's `BASELINE-WARM INSTRS` is 95,124,732,502 against QEMU's 90,025,116,459. The
  board counts every instruction the hart retired in the interval, kernel work included.
- **Not established:** N = 1 per arm.

## vp1 on silicon: the physical regression identical to the Sublet bitstream, and vp1's arms as pre-registered (caplifive_vp1_9ed9a2594, 2026-10-17)

vp1's first board session, the gate before vp2. `caplifive_vp1_9ed9a2594.bit` (sha256 `01072623f8f24b20…`, routed WNS
-15.615) was flashed on the lead's word with readback. The session was pre-registered in
`capstone/tests/rtl-smoke/vp1-bare-2026-10-17/PREREG.md`, and its rule was to stop on any reading that differs from
the Sublet bitstream d93a8d66b. Result lines: `results/board-vp1-9ed9a2594.result-lines.txt` there. Every row is
matched to d93a8d66b's record by image hash.

| set | arms | against d93a8d66b |
|---|---:|---|
| S-16 | 18 | 98 of 98 readings identical |
| Sublet floor | 6 | 77 of 77 readings identical |
| s1gap | 3 | functional readings identical; one timed reading differs, inside d93a8d66b's own run-to-run spread |
| corpus set 7 (PostgreSQL c-repros, process-ABI line, same firmware payload) | 5 rungs | 33 of 33 records identical |

- **vp1's own arms read as pre-registered:**
  - vb-trans, q17-order and vb-trans-plain match vp1's simulated vector and not d93a8d66b's, so the bitstream carries
    vp1's change;
  - vb-trans-off, the flag-off build, matches both.
- **One infrastructure event:** an S-16 arm's JTAG `load_image` timed out before the image started, so it produced no
  reading. It was re-run once with the same image, under a rule pushed before the retry, and read the record's
  vector.
- **Not established:** N = 1 per arm. This is a regression check of the physical profile, not a cost measurement.

## vp2 on silicon: all 25 pre-registered arms read their simulated vectors, and the physical regression is identical to the Sublet bitstream, twice (caplifive_vp2_bf3db3175, 2026-10-17)

vp2's first board session. `caplifive_vp2_bf3db3175.bit` (sha256 `776cdd8c40d98570…`, routed WNS -19.019) was flashed
on the lead's explicit word after vp1's first session ended as pre-registered. The preflight ran on the sealed hash,
and the readback named the bitstream. The session ran unattended from the pre-registered chain, and every step gated
the next. The folder is `capstone/tests/rtl-smoke/vp2-bare-2026-10-17/`, with result lines in
`results/board-vp2-bf3db3175.result-lines.txt`. Every run is matched to its image by hash.

| step | result |
|---|---|
| canary, pass 1 and pass 2 against d93a8d66b | S-16 98/98 and floor 77/77 readings identical in each pass; s1gap's functional readings identical |
| canary, pass 1 against pass 2 | identical by the same rules: 9 of 9 comparisons pass |
| the 25 pre-registered arms | 25 of 25 equal to their board vectors, count and values |
| the 25 arms again, same resident bitstream | 25 of 25 equal to their vectors, and each identical to the first run |
| corpus set 7 (same firmware payload as d93a8d66b's run) | 33 of 33 records identical |

- **The arms:**
  - item D's: the virtual-context runs va-runv..va-runv7, va-barrier, va-q15, and va-csmint in its emulated and
    monitor forms;
  - item A's: va-flat with its control, va-alloc with its three controls, va-ns-collide with its control, and
    va-straddle;
  - vb-trans and vb-trans-plain as their VB_TABLE builds;
  - vp1's q17-order and vb-trans-off, byte for byte.
- **Where the vectors come from:** each one is from simulating that exact image on bf3db3175's RTL, not from the test
  headers, because the board recorder changes some readings.
- **The comparator was checked on this session's own readings.** It says "NOT vp2" for one altered value, a short
  readout, another arm's vector, and va-flat's vector read from va-flat-off's run. So a flag-on arm and its flag-off
  control differ on silicon, as pre-registered.
- **No image failed to start**, in the canary or among the arms.
- **Not established:**
  - N = 2 per arm. The 25 arms ran a second time (pre-registered before it ran) and read identically, as the
    canary's two passes did. Two runs cannot rule out a rarer nondeterminism.
  - This is the bare profile. vp2 under Linux in the virtual profile (Tier 1/2 and the corpus bundles of Tier 3)
    waits on the flat-table module and the pinned kit.

## Juliet SPATIAL on vp2 silicon: every image of a 755-case stratified sample faults or exits exactly as the QEMU silicon-mimic reference, on both trees (caplifive_vp2c_8522d72fe and caplifive_vp2c_8de3c48cf, 2026-10-22)

- **What ran:**
  - The compiler lane's stratified spatial sample: 755 Juliet cases, every one of the 261 functional variants of CWE
    121, 122, 124, 126 and 127, at flow roles 01, 54 and 67.
  - Census build: build.json 806cc24afbc10194, image-set digest 83fddeb7deb79e77, on the cw r60 SDK.
  - Run on both vp2 trees in parallel: board 1 (tree A, caplifive_vp2c_8522d72fe) and board 2 (tree B,
    caplifive_vp2c_8de3c48cf). 24 cold-boot batches per tree, module 54d8a3af, launcher b27afefc.
  - The folder is `capstone/tests/rtl-smoke/vp2-kit-2026-10-17/tier3-smoke/`. The result lines are
    `records/juliet-spatial-b{1,2}.result-lines.txt`; the pre-registration is lane commit 49b04ff8ef6c.
- **The grade is cell by cell against the same build on QEMU** (the compiler lane's tB-mimic run). For each image it
  compares the exit, the fault cause, the fault site (symbol + offset) and whether it timed out. The tool is
  `juliet-obs-compare.py`, whose planted-change control fires.

| | tree A | tree B |
|---|---|---|
| image cells equal to QEMU | all | all |
| all cells, with controls | 1513 / 1513 | 1512 / 1513 (the uaf control, below) |
| bad images faulting at QEMU's site, cause 28 | 716 | 716 |
| MISSED (the same 22 cases as on QEMU) | 22 | 22 |
| NOT-TRIGGERED, pointer-size dependent | 9 | 9 |
| INTRA-OBJECT, NO-READING (the 8 type_overrun memcpy/memmove cases at role 01, below) | 8 | 8 |
| good images CORRECT | 755 / 755 | 755 / 755 in their cells (672 counted, 83 in void batches) |
| pc=0, DRT1, FRTY, Oops, INJS, INJL over 25 transcripts | 0 | 0 |

- **What it supports:** on vp2 silicon, spatial detection over this sample behaves image for image as the QEMU
  silicon-mimic reference. Compact bounds are exact below 4 KiB (cap_compress.c:49), and every Juliet spatial buffer
  is below that (the compiler lane's reading), so this sample tests detection, not rounding.
- **What it does not:**
  - judge.py's CAUGHT verdict needs QEMU's own "Cap mem access OOB" line, which silicon never prints. On a board every
    catch therefore reads NO-READING:unattributed. The attribution of a fault to the overflowed object exists on QEMU
    only.
  - The 8 INTRA-OBJECT cases (verdict INTRA-OBJECT:NO-READING in the QEMU reference's spatial-verdicts.tsv) equal QEMU
    image for image on both trees. The overrun stays inside one object, so the verdict is a NO-READING on QEMU too:
    - four read `unattributed(STRICT-FAIL:size-32)`, faulting cause 28 in memcpy+0xa8 or memmove+0x130:
      CWE121_Stack_Based_Buffer_Overflow__char_type_overrun_memcpy_01, CWE121_..._char_type_overrun_memmove_01,
      CWE122_Heap_Based_Buffer_Overflow__char_type_overrun_memcpy_01 and CWE122_..._char_type_overrun_memmove_01;
    - four read `unexpected-cause`, faulting cause 24 in wmemchr+0x1c:
      CWE121_Stack_Based_Buffer_Overflow__wchar_t_type_overrun_memcpy_01, CWE121_..._wchar_t_type_overrun_memmove_01,
      CWE122_Heap_Based_Buffer_Overflow__wchar_t_type_overrun_memcpy_01 and CWE122_..._wchar_t_type_overrun_memmove_01.
    With them the table sums to 755 (716 + 22 + 9 + 8); before this row it summed to 747.
  - The 22 MISSED are not silicon readings. They miss identically on QEMU: six wchar_t snprintf variants at all three
    roles, and four CWE126/CWE170 cases.
- **The uaf control's cause 13:**
  - The runner's use-after-free control normally faults with cause 25, at the revocation check. In some runs it
    faults instead with cause 13, a load page fault, at the same instruction and the same address.
  - Juliet readings: tree B 3 of 48 runs, tree A 0 of 48. judge.py requires 25, so those 3 batches on tree B are void.
  - A dedicated repeat of 120 runs per tree in one boot read **2 of 120 on tree A and 5 of 120 on tree B**. The reading
    is on both trees, not one, and the launcher trace is identical for both causes.
  - In both causes the use-after-free read is stopped.
  - **Where the 13 comes from** (a further 200 runs per tree, reading the module's own refusal line from the kernel
    ring): tree A 4 of 200 and tree B 1 of 200, and every one is `resolve refused at arena` at its own fault address.
    - So the freed region was already retired and unmapped at the read. That is unconditional, because musl frees
      the 32-byte group's own 4 KiB mapping.
    - In those runs the load took the page fault instead of the revocation verdict. Over all repeats it is 6 of 320
      per tree.
    - Which path lets the page fault win is open. The RTL lane's directed simulation (26 revoke-path arms plus the
      monitor-retire arms) finds NO route to a 13 through a revoked or retired capability, so the 13s are
      silicon-only.
  - **Does a revoked read ever COMPLETE on silicon? Not in 400 tries.** Two arms kept the freed memory MAPPED:
    - a retired region kept mapped by a test launcher, the 13s' own shape, on tree A;
    - a freed object on a page held by live neighbours, on tree B.
    Each arm refused 200 of 200 reads with cause 25, and none completed. The unchanged control in the same two boots
    read 13 in 13 of 400. On the region arm, 0 of 200 against the control's 8 of 200 gives one-sided Fisher p =
    0.0036, and a 95 % bound of 1.5 % per run on a silent read.
  - So in these runs the 13s need the munmap (its TLB maintenance, timing and address reuse), and they do not come
    with completed reads. At the fault, the module reads no arena and no PTE (`arena -1 ... pte rc=-22`, all 7
    examined with that module).
  - **The retire itself was checked too** (the runtime lane's module 9d0ac297, tree B, 400 runs):
    - the ancestor's record read VALID before each of 4,400 accepted retires, and dead after every one;
    - this includes the 10 runs that read cause 13 in that boot;
    - so a retire that fails to take effect is ruled out as the 13's source.

## The batch bitstream on silicon, both boards: item 1 re-arms, item 5 completes sparse-churn, item 6 recycles with generations, and mruby Sublet reads as QEMU (caplifive_vp2c_c721c1a2a, 2026-10-22)

- **The bitstream:**
  - `caplifive_vp2c_c721c1a2a.bit`, sha256 8f4a486f2c96…, routed WNS -18.529; the resident vp2 lineage sealed at
    -19.019.
  - Flashed on the lead's word to board 1 (14:20) and board 2 (15:29). Each read back the new name, and each tree's
    previous bitstream stays registered as the fallback.
  - Folder: `capstone/tests/rtl-smoke/vp2-kit-2026-10-17/`, kits bkit8-batch-*, outputs t3-run-batch-c721c1a2a-b*. No
    earlier record was overwritten. Every run was pre-registered.

| reading | board 1 | board 2 |
|---|---|---|
| s23-cpmp-rearm bare (item 1, namespace-aware CPMP/PC trackers): six re-arm probes ALLOWED → DENIED, total 8 → 14 | batch vector, 25 of 25 | batch vector, equal to board 1's |
| Tier 1: b0-stats, b0-hello, vm-contract | 0, 0, 0 | 0, 0, 0 |
| sparse-churn (S-25/R-57, item 5): every earlier vp2 boot wedged here | completes: 200,000 allocations, 600,041 nodes through a 4,096-record table, 0 collections | the same, identical counts |
| va-alloc-csret bare (item 6, generations in virtual node ids) | VOID (the PREREG counted 20 trace prints; the image prints 17) | PASS: ids 0x10004 and 0x20004 (generations 1 and 2), REC_GEN 2 |
| mruby Sublet + smoke-fit (blocked on the trees by the flat table) | 23 of 23 cells as its batch QEMU reference | — |
| FRTY / FRTC / DRT1 / INJS / INJL / Oops / pc=0 | 0 | 0 |

- **The RTL lane graded s23 and va-alloc against its own pre-registrations by value.** The rows above are as it graded
  them.
- **va-alloc on board 1 is VOID, not a pass**, though its 17 values equal the corrected vector: the vector was
  corrected after that boot. Board 2's boot under the corrected rule is the reading.
- **Still running at this entry:** cpython lt1 and postgres pg-pools (board 1) and cpython lt0 (board 2), each against
  its batch QEMU reference.

## The corpus on the batch bitstream, R-61 on silicon, and bitstream 2 on both boards (caplifive_vp2c_c721c1a2a and caplifive_vp2c_dcc6daf6e, 2026-10-22 to 2026-10-25)

Folder: `capstone/tests/rtl-smoke/vp2-kit-2026-10-17/tier3-smoke/` (README sections and `records/`). Every run was
pre-registered before its boot, and no earlier record was overwritten. Every cell is compared with a QEMU reference
built the same way: the compiler lane's batch-kit references, and for bitstream 2 its 18-bit twin.

**The batch bitstream c721c1a2a, every corpus arm** (dev 7de7f9cd4b00, efa8286b4723, 1f351b6be31c):

| reading | result |
|---|---|
| the pass's 25 arms, 346 cells | 346 of 346 in verdict, 342 in every field; the four are Q-31's ruled ordering (silicon 4/13 where QEMU 24, the same pc) |
| cpython lt1, pg-pools, mruby (stock, Sublet with smoke-fit), perl (stock, Sublet) | every cell as its reference (32, 9, 23, 23, 11, 11) |
| xlang (repro 15, lua-cdp 13), ffmpeg plane (2 arms), sqlite capi (19) | every cell as its reference |
| Juliet temporal (366) and spatial (755) | every non-rand image cell as QEMU (judge.py cannot read CAUGHT on silicon; graded by juliet-obs-compare: spatial 1513/1513, temporal 729/735 with the 5 rand draws equal under seed) |
| the uaf control's cause 13 | 6 of 200 (trees about 2.2 %): unchanged by the batch |
| cpython lt0 18 with application mremap | CAUGHT, cause 28 in mmap_ass_subscript (MISSED without mremap) |

**R-61 on c721c1a2a, both boards, byte-identical:**
- after a refused consuming LDC, and also after a NON-consuming one (from a read-only page, and from a writable page
  with D clear), the next legal load faults with cause 15 at its own address, and the word is not copied
  (dev 1f351b6be31c, 40a35b997697).

**Bitstream 2, dcc6daf6e, on both boards** (dev b9d3857be06f):
- **Its contents:** the 18-bit index, the tracer dropped, and the ring cut, which is R-61's fix.
- **The flash:** routed WNS -9.790, against the batch's -18.529. It was flashed on the lead's word.

| reading | board 1 | board 2 |
|---|---|---|
| s23 / va-alloc (the 18-bit id format: 0x40004, 0x80004) | AS EXPECTED / PASS | identical |
| Tier 1 | identical to the batch | identical |
| hold 100000 at default capacity | HOLD-OK, high_water 105,569 of 262,144 | identical (batch: HOLD-NULL, 64,001 of 65,536) |
| R-61 kits (7 images) | every image its fixed-tree vector | identical |
| the 20 capacity-cell calls (the ten lt1 cells the 16-bit table stopped) | 20/20 verdicts as the twin, high_water up to 106,284 | 20/20, the same verdicts |

- The capacity cells' allocation totals sit 0.25-0.43 % under QEMU's, while the two boards agree within a few records.
  That is a platform offset, and the board's launcher is a different binary.
- The uaf control's silicon-only cause 13 is unchanged by bitstream 2: 2 and 8 of 200 on the two boards (2.5 %). The
  batch read 6 of 200 and the trees about 2.2 %.

## The whole corpus on bitstream 2, both boards: every cell as the 18-bit QEMU twin, and the ten capacity cells now CAUGHT on silicon (caplifive_vp2c_dcc6daf6e, 2026-10-25)

Folder: `capstone/tests/rtl-smoke/vp2-kit-2026-10-17/tier3-smoke/`, the README sections "The corpus on bitstream 2" and
`records/b2bs-*.result-lines.txt`. Every arm was pre-registered before its boot, against the compiler lane's
bitstream-2 references (the 18-bit twin qkit7-b2twin3-q8). Every one of those references equals its batch reference,
except the lt0 and lt1 cells named below.

| arm | board | result against its bitstream-2 reference |
|---|---|---|
| cpython lt1 (mremap relink) | 1 | 32 of 32: CAUGHT 27, against the batch bitstream's 17. All ten capacity cells are CAUGHT at the twin's sites |
| cpython lt0 (mremap relink) | 2 | 31 of 32. Case 18 is CAUGHT (cause 28, mmap_ass_subscript). The one difference is Q-31 case 01 |
| postgres sql0, pg-pools (trimmed) | 2, 1 | 9 of 9 each |
| the 23-arm pass re-read | both | every field equal, except sq0d's three Q-31 cells (19, 20 and 22), as on the batch |
| mruby stock / Sublet, perl stock / Sublet | 1 | 23/23, 23/23, 11/11, 11/11 |
| xlang, plane (2 arms), sqlite capi | 2 | every cell as its reference |
| Juliet temporal / spatial (juliet-obs-compare) | 1 / 2 | 726/735 with seeded 56/56 (the 9 are all rand-driven `_12` draws) / 1513/1513 |

- **What bitstream 2 changes on silicon:** in the runtime lane's silicon tally (38 rows, 1,625 cells), exactly two
  rows differ from the batch bitstream's.
  - **cpython lt1:** CAUGHT 17 → 27, the ten cells the 16-bit table stopped.
  - **cpython lt0:** CAUGHT 15 → 16, case 18, which the mremap relink lets reach its site.
  - Every other row is identical in every count.
- **lt1 was read from the boot's own transcript.** The boot completed (54 steps, `vbatch END rc=0`), but the runner's
  6-hour wrapper budget expired during it. `tier3-appvm-salvage.sh` replays the driver's transcript through the
  session tool's own parse, without touching the board. On a completed session it reproduces that session's read, 32
  of 32.
- **Q-31 (silicon raises cause 4 or 13 where QEMU raises 24, at the same site):** lt0 01 and sq0 19, 20 and 22. The
  verdicts and sites are equal.
- **Each arm is N=1 on this bitstream.** A second pass, graded cell for cell against these readings, is pre-registered
  and running.

## Bitstream 2, N=2: every corpus cell repeats on silicon, mostly cross-board (caplifive_vp2c_dcc6daf6e, 2026-10-24 to 2026-10-25)

Folder: `capstone/tests/rtl-smoke/vp2-kit-2026-10-17/tier3-smoke/`, the README sections "Bitstream 2 N=2" and
`records/b2n2*.result-lines.txt`.
- **Scope:** every arm of the corpus was read a second time on bitstream 2, each pre-registered. Most arms ran on the
  board opposite their first reading.
- **The grade:** each second reading against the FIRST board reading, cell by cell.
  - `n2-grade.py` uses verdicts-compare's fields. It lets only named Q-31 cells differ, and only in cause; its controls
    fire both ways.
  - matrix-compare.py grades the mruby and perl matrices; juliet-obs-compare grades Juliet.
- **Result:** every case cell of every arm is the same.
  - Cross-board arms: cpython lt0 32/32 and lt1 32/32, pymalloc 20+20, the memcached allocator 9+9, wmem 23+23, sqlite
    33+33, the postgres arms (pgc, pgm0, pgm1 and pgm1q15 at 5 each; sql0 9, pg-pools 9), and Juliet temporal and spatial.
  - Same-board arms: the nine plain ffmpeg, memcached and wireshark arms, mruby 23+23, perl 11+11, xlang 15+13, plane
    1+1 and capi 19.
- **The Q-31 cells reproduce exactly.** lt0 01 and sq0d 19, 20 and 22 read the same cause 4/13 again, sq0d on the other
  board, so the named exception was never used.
- **The only differences** are those that are not deterministic by construction:
  - Juliet temporal's rand-driven `_12` draws: 5 of 735 census cells, with the seeded build 56/56;
  - one Juliet spatial uaf-control step of 48 at the silicon-only cause 13 (the rate measured at 10/400).
- **One boot was lost to infrastructure.** A console lease timeout lost capi 10-12; the re-run of 10-19 is identical.

## Bugs caught out of all bugs, per program, on bitstream 2 (caplifive_vp2c_dcc6daf6e, 2026-10-25)

Derived by `capstone/tests/rtl-smoke/vp2-kit-2026-10-17/tier3-smoke/catch-table.py` from the board lane's silicon
tally `records/b2-silicon-tally.tsv` (38 rows, 1,625 cells; `records/b2-silicon-tally.md` says how each row was read).
The script holds the arm-to-program mapping and the out-of-denominator rows, and exits 1 on a missing or duplicated arm,
a row whose counts do not sum to its cells, an out-of-denominator count the row cannot carry, or twin arms that differ.
Each of those three refusals was shown to fire on a mutated tally.

- **Columns:** "malloc" is Sublet only in the system allocator (the vp2-malloc arm, the program's inner allocator
  stock). "Ported" is the program's own inner allocator ported to derive and revoke its children (vp2-nested-pools;
  vp2-pg-pools for PostgreSQL). A corpus with no inner allocator on its path counts the same in both columns.
- **Denominator:** all the program's bugs. A run that stopped before reaching its bug (n, no reading) stays in the
  denominator as neither caught nor missed. Out of the denominator by the lead's decisions: SQLite capi's 7 (null
  dereferences and rows with nothing to catch) and the 11 mruby shim rows of xlang-repro.

| program | bugs | malloc: caught / missed / no reading | ported: caught / missed / no reading |
|---|---|---|---|
| FFmpeg | 65 | 38 / 27 / 0 | 55 / 10 / 0 |
| tshark | 45 | 22 / 23 / 0 | 44 / 0 / 1 |
| memcached | 21 | 13 / 8 / 0 | 19 / 0 / 2 |
| CPython | 52 | 16 / 33 / 3 | 47 / 3 / 2 |
| PostgreSQL | 19 | 7 / 12 / 0 | 15 / 2 / 2 |
| SQLite | 45 | 16 / 27 / 2 | 39 / 6 / 0 |
| Lua and mruby shims | 17 | 16 / 1 / 0 | 16 / 1 / 0 |
| **all seven** | **264** | **128 / 131 / 5 (48.5 %)** | **235 / 22 / 7 (89.0 %)** |
| httpd (APR pools 1, apr-util buckets 8; added 2026-10-26; N=1, not repeated) | 9 | 0 / 9 / 0 | 9 / 0 / 0 |
| **all eight** | **273** | **128 / 140 / 5 (46.9 %)** | **244 / 22 / 7 (89.4 %)** |

- **Against the batch bitstream** (`records/batch-silicon-tally.tsv`, the same script): 127 and 225 of 264. The
  difference is the two CPython rows of the previous entry.
- **Juliet**, not in the seven-program total: temporal 366 of 366, and the spatial sample. The sample's raw reference
  counts are 716 caught, 22 missed and 17 no reading, carried to silicon by the board's cell-for-cell equality (the
  previous two entries). Its 17 are 9 not triggered and 8 intra-object. Quote it in the emulator's classes, per the
  next entry.
- **FFmpeg's 9 inside-one-struct cases and its frame-pool plane** read missed in both columns: one allocation, so object
  bounds cannot separate them.
- **Every cell of the seven is N=2** (the previous entry). httpd is N=1, not repeated (the lead's decision,
  2026-10-26): board 1, every cell as the compiler lane's QEMU reference (dev 6d9e397df3ca's results).
- **The batch tally has no httpd rows;** the script says so and reports the seven, and fails if a tally carries some
  of a program's arms but not all.

## Juliet: what to quote, in one set of classes (the lead's reporting decision, 2026-10-26)

**The decision** (relayed by the runtime lane):
- the full Juliet set is reported on the emulator;
- the FPGA results are all 366 temporal cases and the 755-case spatial sample, which covers all 261 spatial
  functional variants (the Juliet SPATIAL entry above);
- the FPGA matches the emulator on those cases;
- the silicon run of the spatial remainder is stopped.

**Emulator, the full set.** The record is `capstone/bug-corpora/juliet/results/2026-10-19-virtual/` (981ab7a3f3d8),
counted from its verdict TSVs:

| set | cases | caught | missed | intra-object, reported apart | not triggered | good images correct |
|---|---|---|---|---|---|---|
| temporal, CWE-415/416 | 366 | 366 | 0 | 0 | 0 | 366 / 366 |
| spatial, CWE-121/122/124/126/127 | 9,138 | 8,600 | 60 | 144 | 334 | 9,138 / 9,138 |

- **Missed:** all 60 are CWE170 cases. The catch is an over-read past the copy, and whether it reaches the bound
  depends on whether a NUL follows the copy, so these cells are value-dependent on any platform.
- **Intra-object:** the 144 are all NO-READING, by reason 102 unexpected-cause, 34 unattributed(STRICT-FAIL:size-32),
  and 8 seeded variants of the two (6 + 2). They overflow inside one allocation, so they are reported apart, as
  outside what object bounds can separate.
- **Not triggered:** the 334 are 220 NOT-TRIGGERED:wide-snprintf and 114 NOT-TRIGGERED:sizeof-ptr. The latter's
  overflow size depends on `sizeof(pointer)`, which is 16 here; the record's mechanism probe reads `int64_t*` = 16.
- **False positives:** 0.
- The five columns sum to 9,138. Any text that quotes 8,600 / 60 / 144 must quote the 334 too, or the gap reads as
  unreported failures.

**The silicon sample, in the emulator's classes.** Joining the 755 sample cases against the record:

| | caught | missed | intra-object | not triggered |
|---|---|---|---|---|
| the record's verdicts on the 755 | 717 | 3 (CWE170) | 8 | 27 (18 wide-snprintf + 9 sizeof-ptr) |
| the bitstream-2 QEMU reference, raw labels (= silicon, cell for cell) | 716 | 22 | 8 | 9 |

- **The raw "22 missed" is not the emulator's missed class.**
  - The board-reference runs take no twin reading, and judge.py relabels the wide-snprintf family only from the
    case's own twin. So those 18 cases read MISSED there and NOT-TRIGGERED in the record.
  - The other 4 are CWE170.
- **Against the record, the reference moves 23 cases (classify-moves.py reads the same 18, 3, 2):**
  - the 18 relabels above;
  - 3 value-dependent CWE170 cases, 2 caught → missed and 1 missed → caught;
  - 2 intra-object reason relabels, which stay NO-READING.
- **Quote the sample as 717 / 3 / 8 / 27,** equal to the emulator cell by cell (1,513 / 1,513 on bitstream 2). Do not
  quote "22 missed" next to the full set's "60 missed, all CWE-170": on one page the two contradict each other.
- The Juliet SPATIAL entry above now carries the intra-object row (8), so its rows sum to 755. Its "all cells equal"
  row covers the 8.

**Build flag.**
- The 2026-10-19 record was built with `+movc-keeps-integer-source`, per its summary's sdk codegen and all three run
  fingerprints. Board images are built without it (lead decision 2026-10-20, C-32). That includes the sample and the
  remainder, whose SDK `t3-freeze-nb-nomovc-cw-r60` carries `-movc-keeps-integer-source`.
- The full-set figure is carried over to the board build by two results:
  - the sample above;
  - the remainder rerun on bitstream 2's twin, 5ba00233d449: 8,383 cases, 0 unexpected against the record, CAUGHT
    7,873 against 7,883, and the 10 are all CWE170 (`capstone/tests/bitstream2-board-refs/README.md`).
- So 8,600 is an emulator figure for the virtual-profile build. Wherever prose says "the same binaries" ran on both,
  it must say which figure it uses: the sample's, or the remainder rerun's.

## Juliet on bitstream 2: "the FPGA matches the emulator" checked record by record, and the spatial remainder's two parts read before the stop (board lane, 2026-10-26)

- **The scope** is the previous entry's: the lead's reporting decision.
  - The reason given for it: the sample covers every defect variant, and the remaining spatial cases differ from it only
    in their control-flow wrappers.
- **How it is graded:** every reading below by `juliet-obs-compare.py`, cell for cell, against the bitstream-2
  reference.
  - That reference is the compiler lane's 18-bit twin, qkit7-b2twin3-q8. It equals the batch bitstream's reference cell
    for cell (its REST-B lines: "juliet temporal batch -> b2: cells 366/366 differ 0" and "juliet spatial batch -> b2:
    cells 755/755 differ 0").
  - The board lane re-ran each compare from the kept observations on 2026-10-26, with no board involved, and read the
    same counts.

| reading | record (`tier3-smoke/records/`) | cells equal to the emulator |
|---|---|---|
| spatial sample, first, board 2 | `b2bs-juliet-spatial-b2.result-lines.txt` | 1513 / 1513 |
| spatial sample, N=2, board 1 | `b2n2-juliet-spatial-b1.result-lines.txt` | 1512 / 1513; the one is the uaf CONTROL (1 of 48 steps at the silicon-only cause 13), no case cell |
| temporal, first, board 1 | `b2bs-juliet-temporal-b1.result-lines.txt` | census 726 / 735, seeded 56 / 56 |
| temporal, N=2, board 2 | `b2n2b-b2.result-lines.txt` | census 727 / 735, seeded 56 / 56 |

- **What "equal" means for temporal:** every census difference (9, then 8) is a rand-driven `_12` draw. Those cases take
  a random branch, so a census run cannot be compared draw for draw. They are scored by the seeded build, which pins
  the draw and reads 56 of 56 both times.
- **The two spatial remainder parts read before the stop** are recorded but counted in no total:
  - part01 on board 2 (`b2bs-juliet-rem-part01-b2.result-lines.txt`, 699 cases):
    - census 1390 / 1401, the 11 being 10 `_12` draws and 1 uaf-control step;
    - seeded 90 / 92, the 2 being ISSUES Q-34: a misaligned plain load that the twin completes and silicon traps with
      cause 4. The semantics owner ruled that silicon is the reference, and its grading reads NO-READING (the run
      stopped before its bug).
  - part02 on board 1 (`b2bs-juliet-rem-part02-b1.result-lines.txt`, 699 cases): census 1388 / 1401, all 13 `_12`
    draws; seeded 96 / 96.
  - Parts 03 and 04 were stopped mid-run without a reading. Parts 05-12 did not run.
  - Q-34 does not touch the sample: every sample case cell equals the twin, and no sample or temporal reading on
    bitstream 2 has a cause 4.

## R-58, R-59 and Q-24 confirmed on silicon at N=2 cross-board, on bitstream 2 (caplifive_vp2c_dcc6daf6e, 2026-10-26)

- **What ran:** the rtl lane's bare kit (`capstone/tests/rtl-smoke/r58-r59-q24-bare-2026-10-26/`, on dev since
  0aa2a8afb38e from 30117b74cc8f, with its own PREREG.md). It runs six bare images, one cold boot each, on both boards. No new bitstream.
  The runner is `tier3-smoke/tier3-rfix-bare.sh`, graded by `rfix-grade.py`, which reads the PREREG table from the
  kit itself.
- **Result:** every image reads its pre-registered vector EXACTLY on both boards, and the two boards' vectors are
  identical. Records: `tier3-smoke/records/b2bs-rfix-bare-b{1,2}.result-lines.txt`.

| fix | image(s) | reading |
|---|---|---|
| (control) | va-runv | exact on both boards; a mismatch would have voided the session |
| R-58 | va-srevroot | exact: CONFIRMED ON SILICON |
| R-59 | va-runv-r59, va-runv-r59-low | both exact: CONFIRMED ON SILICON |
| Q-24 | q24-deleg-on, with q24-deleg as its control | both exact: CONFIRMED ON SILICON |

- Pre-registered at the board lane's 14fe83614573, before the boots. Every prediction holds.
- ISSUES R-58, R-59 and Q-24 read CONFIRMED ON SILICON from 0aa2a8afb38e (the rtl lane, which re-checked these result
  lines independently: 12 of 12 vectors match, with a negative test).

## The silicon-only cause 13 on the uaf control is not H1: every event read has MPRV = 0 in the context's saved mstatus, on both boards (caplifive_vp2c_dcc6daf6e, 2026-10-26)

- **The question** (the rtl lane's bitstream-3 scope note, step 0a): does the silicon-only cause 13 come from H1, a
  context mstatus with MPRV = 1 and MPP != 3, which would turn the capability check off while translation stays on?
- **The instrument:** the runtime lane's module 1a4cae57a9f7ffc5 (branch runtime/pin-pte-census ea83c374ae37) with
  `fault_mstatus=1`.
  - It prints the context's mstatus, as the escape saved it at frame +920, after every "resolve refused" line.
  - The rtl lane read that word at dcc6daf6e as the live mstatus_q, unmodified.
  - The parameter was read back on every boot.
- **The runs:** the uaf control, x200 per boot, on kits bkit9-b2-ms1/ms2 (bitstream 2's kits with only the module
  swapped). Records `tier3-smoke/records/b2bs-uaf-ms-b2`, `b2bs-uaf-ms200-b1` and `b2bs-uaf-ms200-b2`.

| boot | cause-13 events | refusals | every mstatus line |
|---|---|---|---|
| 0a, board 2 | 1 of 200 | 2 | 0xa00002000, MPRV 0, MPP 0 |
| x200, board 1 | 3 of 200 | 6 | 0xa00002000, MPRV 0, MPP 0 |
| x200, board 2 | 6 of 200 | 10 | 0xa00002000, MPRV 0, MPP 0 |

- **H1 is refuted for all 10 events read, on both boards.**
  - The word is non-zero and the same in every event, so the escape wrote it.
  - By the pre-registered rule, H2-H4 remain, and the aperture instrument goes into bitstream 3.
- **Every refusal printed its mstatus line, and no cause-25 run printed one.**
- **The rate:** with the bitstream-2 uaf x400 record (10 of 400), the cause-13 rate is 20 of 1,000 uaf-control runs.
- **Not predicted:** two of board 2's six events carried ONE refusal instead of two. The boot's whole dmesg confirms
  this. Every earlier event read for refusals carried two. This is unexplained.
- **Pre-registrations** (board lane): aeb1d8d3bbbf (0a), e97af7bb27bb and its addendum e50f65806556 (x200 per board).

## A misaligned plain access inside a context traps on silicon (cause 4 load, cause 6 store) and completes on the QEMU twin: Q-34, both halves read (caplifive_vp2c_dcc6daf6e, 2026-10-26)

- **The probe:** `tier3-smoke/misal-store.c`, one 32-byte object with every access inside it, on the pinned
  bitstream-2 corpus kits. One boot per board, plus the twin qkit7-b2twin3-q8 run board-free.
  Records: `tier3-smoke/records/b2bs-misal-b{1,2}.result-lines.txt` and `misal-twin.result-lines.txt`.
- **Silicon, both boards identical:**
  - `lw` at +1 reads cause 4;
  - `sw` at +1, `sd` at +1 and `sd` at +4 read cause 6, each at its own instruction;
  - the aligned `sw`/`sd` controls return before and after.
- **The twin** completes all four misaligned accesses.
- **Why it matters for the corpus:** the semantics owner ruled that silicon is the reference (ISSUES Q-34). A case
  whose path performs a misaligned plain access stops at the alignment trap on silicon, and is graded NO-READING (the
  run stopped before its bug). The twin's prediction for such a case is wrong by construction until the twin traps too.
  - In the bitstream-2 Juliet readings, only two spatial remainder cells (CWE135_12 seeded, part01, uncounted) were
    affected.
  - No counted cell was affected: the sample and the temporal set have no cause 4 on silicon.

## The perf evaluation's counters on silicon: S-mode reads cycle and instret, and dev's new module revision passes its Tier 1 contract (caplifive_vp2c_dcc6daf6e, board 1, 2026-10-26)

- **What ran:** one boot on board 1. The kit is bkit9-b2-b1 with only the runtime lane's bench build swapped in:
  launcher 978c09d61f774315, module 9c60fb53f80ce67e (dev c2b137cdfee6's revision plus a compile-time-only instrument
  that sums cycle and instret across CSRUNV). The images are v7.
  Record: `tier3-smoke/records/b2bs-perfprobe-b1.result-lines.txt`.
- **Tier 1 contract:** `ok` reads VIRTUAL_APPLICATION_OK, exit 0; `stale` is denied with cause 25, exit 139.
- **The counters read on silicon:** an empty marked region costs about 20,400 instructions and 18 module entries.
  - A 1e7-iteration loop adds 2e7 + 1,877 to 1,989 instructions at about 1.52 cycles per instruction, with 15 more
    entries.
  - The excess, about 125 instructions per extra entry, is counted inside the window. At the main run's scale it is
    about 1e-4 of a reading, so it is not corrected. Entries are recorded beside every reading.

## The perf evaluation's main run on silicon: 864 of 880 processes pass in both arms; the 16 failures (ludcmp, st) are R-62's divide/sqrt rounding, which reads on silicon exactly as simulated (caplifive_vp2c_dcc6daf6e, both boards, 2026-10-26)

- **What ran:** the runtime lane's perf kits, T1 and T2 arms per process, on both boards. Records are under
  `tier3-smoke/records/`.
  - **Batch 1:** k1-k4, 100 programs, 856 processes; the split was decided by k1's firmware, 23,759,368 B, under the cap.
  - **Batch 2:** b2k1, coremark, matmult-int and rv8-dhrystone, 24 processes.
  - The kits are bkit10-perf-b1/b2 (launcher 978c09d61f774315, module 9c60fb53f80ce67e, v7 images).
- **Functional result:** 864 of 880 processes pass (rc 0, every warm-up and timed BENCH line, BENCH-DONE failed=0), in
  both arms. The 16 failures are exactly ludcmp and st: every process, both arms, every iteration VERIFY-FAILED, with no
  fault.
  - One k3 process (frac) first read as a failure. A console heartbeat had landed mid-line in its warm-up BENCH line, so
    the failure was the instrument's. The readers now strip heartbeat lines and say so.
- **Attribution: R-62, on silicon.**
  - **The FP discriminator (one boot)** read the same failures in ludcmp and st native, outside any context. FP state
    also survives escapes (fp-escape and fp-divsqrt bad=0 everywhere). So it is the FPU, not the capability system.
  - **The rtl lane's bare kit (fp-all 07692df2c3710353)** read its simulated vector exactly on silicon: 23 of 512
    fdiv.d and 19 of 512 fsqrt.d results 1 ulp low, with the same first misses. It read the same on both boards, the
    UART lines byte-identical (N=2 cross-board).
  - **minver's silicon state hash** (0x74ceeb9e3de2c383, all 48 lines) equals the rtl lane's RTL-rounding host model
    exactly. The IEEE twin reads 0xd6cc5fbda167dc7b.
  - **The model's prediction for nbody** (PASS, from its executed path; written before nbody ran) held in all 8
    processes.
  - **The same model predicts check = twin** for the six FP programs whose silicon hash equals the twin's (cubic, fir,
    newlib-exp, newlib-log, sqrt and whetstone). The rtl lane ran host replicas built from each program's compile
    lines, whose IEEE builds reproduce the twin. This covers each program's own arithmetic, not its libm calls.
  - ludcmp divides in single precision only. That half rests on the discriminator and the host model; the bare kit
    tests the double operations.
- **check= against the QEMU twin, per program:** 61 EQUAL, 1 DIFFERS (minver, as above), 41 carry no state hash
  (0x0 on both sides, which tests nothing).
  - **Verifies, read from the files each program's compile lines name** (census-verify.py): 33 of batch 1's 92 BEEBS
    verifies are upstream's no-op `return -1`, so for those a VERIFY pass checks nothing.
  - **11 programs carry neither a real verify nor a hash:** fasta, miniz, miniz-libc, rijndael, sglib-dllist(-libc),
    sglib-hashtable(-libc), stb_perlin, trio-snprintf(-libc). Their silicon output is unchecked in this run.
- **Timing readings** (cycles, instret and module entries per iteration) are in the per-process READ lines and the
  transcripts. The T1-against-T2 analysis is the runtime lane's.

## R-63 on silicon: the divider applies RDN as RUP and RUP as RDN, and truncates under RMM, on both boards (caplifive_vp2c_dcc6daf6e, 2026-10-26)

- **What ran:** the rtl lane's bare kit (fp-rm.bin 45a7397cc4d4f099, board_rec 0x80003000; its PREREG at llvm-capstone
  75f129f56497), one cold boot on each board. Pre-registered at 411e93dc1ebc. Records:
  `tier3-smoke/records/b2bs-fprm-bare-b1.result-lines.txt` and `-b2`.
- **Reading:** both boards give SR 16 and the vector the rtl lane simulated on bitstream 2's RTL, byte for byte, and
  they are identical across the boards.
  - 1/3, -1/3 and sqrt(2) are correct under RNE and RTZ.
  - RDN gives RUP's results, and RUP gives RDN's.
  - RMM truncates sqrt(2) to 0x3ff6a09e667f3bcc.
- **Reach:** none in the perf evaluation. Across its 152 T1 images, no fdiv/fsqrt carries a static directed mode, and
  fcsr is written only by the runtime's fesetenv, which no program object references. The perf run's FP failures are
  R-62's alone.

## Sublet spatial (T1) against spatial + temporal (T2) on silicon: what per-object lifetimes cost (caplifive_vp2c_dcc6daf6e, both boards, 2026-10-26)

**What T2/T1 measures.** T2 is the default heap: a CDERIVE child per allocation, plus a CREVOKE and a scrub on free.
T1 is the same heap with `CAPSTONE_HEAP_LIFETIMES=0` and `CAPSTONE_HEAP_SCRUB_FREE=0`. In both arms, every access is
checked against a lifetime node in hardware: the mapping's node in T1, the object's in T2. So T2/T1 is the marginal
cost of per-object lifetimes plus scrub-on-free, not the cost of temporal safety as a whole.

**How it was measured.**
- **Programs:** CoreMark (a CoreMark-derived workload), 7 of RV8's 8, and BEEBS's 80 distinct programs (78 measured;
  ludcmp and st are below). These are 13 "-libc" variants routing BEEBS's bump allocators to malloc/free. All are
  virtual-profile Linux processes at -O2.
- **Counters:** cycles and instret inside the program's context only, from the module's
  `CAPSTONE_VM_BENCH_COUNTERS`, read around each timed iteration.
- **Layout:** controlled by construction. heap.c is last and padded; allocating programs are spread over 4 allocator
  pads.
- **Sampling:** 4 processes × 5 timed iterations per arm (11 × 1 for 4 single-iteration programs). The number was
  derived from a pilot's variance components for a ±1 % target, and pre-registered.
- **Arms:** run in ABBA order in the same boot on the same board. Programs were split across the two boards.
- **Statistic:** T2/T1 is the ratio of the arms' mean process-mean log cycles, with a Welch 95 % interval and a
  two-level bootstrap.
- **Records:** `capstone/benchmarks/virtual/results/2026-10-26-bitstream2/`, regenerated by `perf-analyze.py`.

**Per suite** (geomean of per-program T2/T1 in cycles, 95 % two-level bootstrap interval):

| suite | programs | T2/T1 | 95 % | T2 slower / faster / no difference |
|---|---|---|---|---|
| BEEBS (upstream) | 78 | 0.9997 | 0.9991–1.0002 | 0 / 2 / 76 |
| RV8 | 7 | 1.0245 | 1.0228–1.0261 | 4 / 1 / 2 |
| CoreMark | 1 | 1.0002 | 0.9997–1.0012 | — |
| BEEBS "-libc" (allocators routed to malloc) | 13 | 1.1067 | 1.1048–1.1085 | 9 / 0 / 4 |
| controls (ctl-empty, ctl-loop) | 2 | 1.0007 | 0.9972–1.0045 | 0 / 0 / 2 |

**Where the cost appears:** only in programs that allocate and free inside the timed region. Cycles and instructions,
T2/T1, with the cycle interval:
- miniz-libc: 2.165 [2.156, 2.174], instret 1.265.
  - Measured: +1.46 M instructions per iteration (36 frees of ~300 KiB buffers) and 1,714 against 589 escapes per
    iteration.
  - The reading, inferred and not separately measured: the instructions are scrub-on-free just before the buffers are
    unmapped. The extra escapes would be first-touch faults on pages the program never wrote, each flushing the TLBs on
    the switcher's satp write.
  - A T3 arm (lifetimes without scrub) would split the two costs. Its SDK and images are built.
- sglib-*-libc (5 programs): 1.074–1.093, instret 1.033–1.040.
- rv8-norx 1.081; ctl-*-libc 1.035–1.050; rv8-miniz 1.053; rv8-aes 1.037.
- Every program with no allocation in its timed region: T2/T1 from 0.994 to 1.003, and instret equal in both arms.
- **Small effects at equal instret** (miniz 0.9987, recursion 0.9991, rv8-qsort 0.9991, rv8-dhrystone 1.0026) are
  statistically resolved but are not explained by the change. Read them as residual cache or layout effects.

**Limits.**
- ludcmp and st: their silicon results fail verification natively too, through R-62 (the FPU's divide/sqrt
  rounding). Their T2/T1 is 1.000; both arms run identical arithmetic.
- minver's silicon result also deviates (R-62).
  - On bitstream 3, where R-62 and R-63 are fixed, all three are correct; see the section on the bitstream-3 rerun.
- R-64 (the divide/sqrt unit's fflags, and its overflow values under a directed rounding mode) cannot reach any of
  these images.
  - The census disassembled all 654 T1/T2/T3 images with FP decoding (`--mattr=+f,+d`).
  - No image tests a flag: no frflags or fetestexcept.
  - No image sets a directed mode: no fsrm, and all 408 fdiv/fsqrt encode rm=dyn.
  - The only FP-CSR instructions are the runtime's fenv.c pair, used by the pthread save/restore (frcsr/fscsr), and
    compiler-rt's long-double rounding hooks (frrm, csrs fflags).
- R-66 (fdiv.s/fsqrt.s on a register that is not NaN-boxed) cannot reach them either.
  - Every source of all 84 fdiv.s, in all 654 images, was last written by a single-precision op.
  - The census walks back to each source's last writer; its control flags `fmv.d.x` and `fadd.d` writers.
  - minver's one loop-carried source was resolved by hand: every writer of fa1 in `minver` is fmv.s, flw or fdiv.s.
- R-65 (an fdiv result just below the smallest normal reads zero) depends on the value, so it cannot be censused
  statically. It is unfixed in bitstream 3 too.
  - The rtl lane counted it dynamically, with a host replica that returns the IEEE result and classes every
    fdiv/fsqrt.
  - Over every division, none of the three programs produces a tiny result (|r| ≤ the smallest normal, which
    contains R-65's band) or an overflow: ludcmp's 285,600 fdiv.s, st's 943,000 fdiv.d plus 9,200 fsqrt.d, and
    minver's 356,399 fdiv.s.
  - minver has one special-operand division; there R-64 changes only the flags.
  - The replica's fidelity is anchored for minver only: its state hash equals the twin's, 0xd6cc5fbda167dc7b.
    ludcmp and st carry no hash (0x0).
  - So the bitstream-3 prediction for the three (twin bit-exact) rests on R-62/R-63 alone.
- 11 programs' outputs are unchecked: no real verify and no state hash.
- duff and lcdnum came out at ±3.4 % and ±2.8 % (between-process noise above the pilot's). They are reported as
  measured, with no top-up.
- The boot × arm interaction was not measured in the main run, where each program ran in one boot. The T3 boots below
  re-measure T2/T1 for the 15 allocating programs in a second boot. 14 of 15 overlap; miniz-libc differs by 0.8 %.

## ludcmp, st and minver on bitstream 3: correct, with T2/T1 = 1.000 (caplifive_vp2c_e7af48457, board 2, 2026-10-27)

- **What ran.** The bitstream-2 main run's T1 and T2 images for the three R-62-affected programs, in one boot on
  board 2 after the bitstream-3 flash, at the main run's dimensions.
  - Pre-registered on runtime/bench-counters at 8bfc279da208.
  - Data and recipe: `capstone/benchmarks/virtual/results/2026-10-27-bitstream3-fpu/`.
- **The board ran the fixed divider.** The first step ran ludcmp and st natively, outside any context.
  - These are the same binaries that read VERIFY-FAILED on 4 of 4 iterations (failed=4, rc 1) on bitstream 2.
  - On bitstream 3 both read failed=0 and rc 0.
- **Correctness.** All 24 processes pass in both arms.
  - minver's check= is the QEMU twin's, 0xd6cc5fbda167dc7b, on every iteration. Bitstream 2 read 0x74ceeb9e3de2c383.
    So its bitstream-2 deviation was R-62's, as attributed.
  - ludcmp and st have no hash; their own verify passes.
- **Timing.** T2/T1 is ludcmp 1.0004 [0.9986, 1.0021], minver 1.0000 [0.9990, 1.0010] and st 1.0000 [0.9982, 1.0019].
  None allocates in its timed region, as predicted.
  - These are bitstream-3 rows. The bitstream-2 suite geomeans are not recomputed with them.

## Where temporal safety's cost comes from: per-object lifetimes (T3) against scrub on free, on silicon (caplifive_vp2c_dcc6daf6e, both boards, 2026-10-27)

**What T3 is.** T3 keeps per-object lifetimes (a CDERIVE child per malloc, a CREVOKE per free) and drops the scrub on
free. So T3/T1 is the lifetimes' cost, T2/T3 the scrub's, and their product is T2/T1.
- The arm ran for the 15 programs that allocate inside the timed region. Every other program reads T2/T1 at 1.003 or
  below with equal instret.
- All three arms of a program ran in one boot (ABCCBA), at the main run's dimensions.
- 201 of 201 processes pass. The pre-registration is runtime/bench-counters edea56432aaa, with two amendments made
  before any data was read.
- The data and the regeneration recipe are in `capstone/benchmarks/virtual/results/2026-10-27-t3-bitstream2/`.

**Per program** (cycles; Welch 95 %):

| program | T3/T1, lifetimes | T2/T3, scrub | T2/T1, both | escapes T1 / T3 / T2 |
|---|---|---|---|---|
| miniz-libc | 1.002 [0.997, 1.007] | 2.178 [2.167, 2.188] | 2.182 [2.175, 2.189] | 589 / 590 / 1714 |
| sglib-dllist-libc | 1.062 [1.053, 1.070] | 1.026 [1.017, 1.035] | 1.089 [1.080, 1.098] | 148 / 168 / 168 |
| sglib-hashtable-libc | 1.058 [1.053, 1.063] | 1.024 [1.019, 1.030] | 1.084 [1.078, 1.090] | 160 / 181 / 181 |
| sglib-listinsertsort-libc | 1.064 [1.054, 1.074] | 1.023 [1.014, 1.032] | 1.089 [1.077, 1.100] | 157 / 178 / 178 |
| sglib-listsort-libc | 1.062 [1.055, 1.070] | 1.027 [1.021, 1.034] | 1.091 [1.083, 1.099] | 157 / 178 / 178 |
| sglib-rbtree-libc | 1.048 [1.042, 1.055] | 1.022 [1.015, 1.029] | 1.071 [1.063, 1.080] | 130 / 148 / 148 |
| ctl-stack-libc | 1.020 [1.012, 1.027] | 1.029 [1.022, 1.036] | 1.049 [1.042, 1.056] | 69 / 77 / 77 |
| ctl-string-libc | 1.020 [1.015, 1.024] | 1.012 [1.007, 1.017] | 1.032 [1.027, 1.037] | 55 / 63 / 63 |
| ctl-vector-libc | 1.018 [1.009, 1.027] | 1.030 [1.022, 1.039] | 1.048 [1.041, 1.056] | 71 / 81 / 82 |
| rv8-norx | 1.000 [1.000, 1.000] | 1.080 [1.079, 1.081] | 1.080 [1.079, 1.081] | 149 / 149 / 149 |
| rv8-miniz | 1.000 [0.992, 1.008] | 1.056 [1.048, 1.063] | 1.055 [1.047, 1.064] | 99 / 99 / 143 |
| rv8-aes | 1.000 [0.996, 1.004] | 1.037 [1.032, 1.041] | 1.036 [1.032, 1.041] | 91 / 91 / 91 |
| rv8-primes | 0.998 [0.988, 1.007] | 1.004 [1.002, 1.006] | 1.001 [0.992, 1.011] | 39 / 39 / 39 |
| huffbench-libc | 0.997 [0.985, 1.009] | 1.003 [0.998, 1.008] | 1.000 [0.988, 1.012] | 138 / 138 / 138 |
| rv8-qsort | 1.000 [0.999, 1.001] | 1.000 [0.999, 1.001] | 1.000 [0.999, 1.001] | 164 / 164 / 164 |

**Readings.**
- **The two costs fall in different places.**
  - Per-object lifetimes cost 2–6 % in the programs that allocate many small objects: sglib-* and ctl-*.
  - They cost nothing measurable in rv8, and nothing in miniz-libc.
  - Scrub is the larger cost wherever buffers are large: miniz-libc ×2.18, rv8-norx 8 %, rv8-miniz 5.6 %, rv8-aes
    3.7 %.
- **miniz-libc's ×2.18 is the scrub alone.** The scrub carries 99.8 % of log(T2/T1), against the pre-registered
  threshold of > 80 %.
  - The extra escapes appear only with the scrub (590 → 1714), and instret rises 26 % only with it.
  - rv8-miniz, the same compressor, shows the same signature at small scale: escapes 99 → 143 only in T2.
  - This supports the main run's inferred mechanism: free zeroes large buffers just before they are unmapped,
    touching pages that were never used. The escape counts are the evidence. The page-fault attribution itself
    is still inferred.
- **The escapes in sglib-* and ctl-* come with the lifetimes**, not the scrub: they rise T1 → T3 and stay at T2.
- **rv8-norx's scrub costs 8 % of cycles for 1 % more instructions.** That is memory traffic, not work.
- **Suite geomeans over these 15 programs:**
  - BEEBS-libc (10): T3/T1 1.0347 [1.0326, 1.0369], T2/T3 1.1021 [1.1001, 1.1041];
  - RV8 (5): T3/T1 0.9994 [0.9973, 1.0013], T2/T3 1.0347 [1.0330, 1.0363].

**Pre-registered checks** (t3-checks.txt):
1. Instret order T1 ≤ T3 ≤ T2 (0.1 % tolerance): holds for all 15.
2. miniz-libc's scrub share > 0.80: holds at 0.998; T3/T1 = 1.002, against the < 1.17 predicted.
3. T2/T1 replicate, interval overlap with the main run: holds for 14 of 15.
   - **Miss: miniz-libc**, 2.182 [2.175, 2.189] here against 2.165 [2.156, 2.174] in the main run.
   - That is a boot effect of 0.8 % on the most memory-bound program. It is reported as measured, with no top-up.

**What this does not measure.**
- The always-on hardware lifetime check is in every arm.
- Skipping the scrub for a free that is about to unmap was not built or measured. That is the runtime improvement the
  miniz-libc reading suggests.

## T3 on the other 88 programs: neither lifetimes nor scrub costs anything measurable where the timed region does not allocate (caplifive_vp2c_e7af48457, both boards, 2026-10-27)

- **What ran.** T1, T3 and T2 for each of the 88 programs that the section above left out, so all 103 programs now
  have the three arms. All three arms of a program ran in one boot, at the main run's dimensions.
  - 1119 of 1119 processes pass, over four boots: kits t3a1–t3a4.
  - The 88 ran on bitstream 3 and the 15 on bitstream 2. The two sets are reported side by side and never pooled.
  - Pre-registration 92e59181f84d, pushed before any boot. The checks script was committed before any transcript
    was read.
  - Data and regeneration recipe: `capstone/benchmarks/virtual/results/2026-10-27-t3all-bitstream3/`.
- **Geomean over the 88** (cycles; two-level bootstrap 95 %):
  - T3/T1 (lifetimes) 1.0000 [0.9997, 1.0004];
  - T2/T3 (scrub) 1.0002 [0.9996, 1.0010];
  - T2/T1 1.0003 [0.9996, 1.0011].
- **Per program.**
  - Every T3/T1 and T2/T3 point lies within 1 %, except lcdnum and ctl-empty, whose intervals contain 1 (below).
  - Five programs have a Welch interval that excludes 1 in some pair, none by more than 0.34 %:
    - sglib-rbtree and trio-snprintf read T3/T1 1.0034 and 1.0017 and T2/T3 0.9967 and 0.9981, so their T2/T1 holds
      at 1.000. That is a property of the T3 images, not a cost.
    - wikisort T3/T1 0.9998;
    - rv8-sha512 T2/T3 1.0001;
    - stringsearch1 T2/T1 1.0007.
- **Pre-registered checks.**
  1. check= is one value across the three arms for all 88. It equals the QEMU twin's hash for all 50 programs that
     have one.
  2. instret agrees within 0.025 % (crc32 the largest), against 0.1 %.
  3. Two misses of the 1 % per-program band:
     - **lcdnum** T2/T3 0.9846 [0.964, 1.006]. It is the noisiest program: single iterations read 7–17 % below
       their process's median, in every arm.
     - **ctl-empty** T2/T3 1.0315 [0.935, 1.138]. One T2 process read about 15 % high in all five iterations.
       Its timed region is 0.3 M cycles, and its instret and entries equal the other processes'.
     - Both geomeans lie inside [0.995, 1.005].
  4. This run's T2/T1 interval overlaps the main run's for all 88.
- **Reading.**
  - The cost of temporal safety in these benchmarks is confined to the 15 programs that call the runtime's
    malloc/free in the timed region.
  - Where they do not, enabling per-object lifetimes and the scrub changes nothing measurable. All three geomeans'
    intervals contain 1 and lie within 0.11 % of it.
- **Instruments.** The driver's heartbeat split guest lines four times, once inside a `check=` field.
  - parse-board.py now rejoins them, and t3all-checks.py keys the twin's table by suite as well as name
    (b729deaf33d2).
  - On bitstream 2 the only split was a warm-up row, so no committed ratio changes.

## Every program on one bitstream: the 15 allocating programs rerun on bitstream 3, and the suite figure BEEBS / RV8 / CoreMark (caplifive_vp2c_e7af48457, both boards, 2026-10-28)

- **What ran.** The bitstream-2 T3 kits `perf/main3b/t3k1..3`, unchanged (same images, launcher and run scripts), on
  bitstream 3. With the section above, all 103 programs now have T1, T3 and T2 on bitstream 3, each program's three
  arms in one boot.
  - 201 of 201 processes pass, over three boots.
  - Why: the lead asked for one figure with three groups, BEEBS, RV8 and CoreMark, each with T1, T3 and T2. A suite
    geomean must not mix bitstreams.
  - Pre-registration 811dc7a43eb3, pushed before any boot. Every check was shown to fire on tampered inputs.
  - Data and regeneration recipe: `capstone/benchmarks/virtual/results/2026-10-28-t3heap-bitstream3/`.
- **Suite geomeans over all 103 programs, bitstream 3** (cycles; two-level bootstrap 95 %):

  | group | programs | T3/T1 (lifetimes) | T2/T3 (scrub) | T2/T1 |
  |---|---|---|---|---|
  | BEEBS | 93 | 1.0038 [1.0034, 1.0042] | 1.0104 [1.0099, 1.0108] | 1.0142 [1.0137, 1.0147] |
  | — upstream | 80 | 1.0001 [0.9997, 1.0004] | 0.9999 [0.9994, 1.0003] | 1.0000 [0.9995, 1.0004] |
  | — on libc malloc | 13 | 1.0273 [1.0257, 1.0288] | 1.0772 [1.0755, 1.0788] | 1.1065 [1.1050, 1.1081] |
  | RV8 | 7 | 0.9999 [0.9984, 1.0014] | 1.0248 [1.0234, 1.0263] | 1.0247 [1.0231, 1.0263] |
  | CoreMark | 1 | 1.0004 [0.9992, 1.0021] | 0.9998 [0.9980, 1.0019] | 1.0003 [0.9990, 1.0022] |

  - BEEBS here is the lead's grouping for the summary figure: the 80 upstream programs and the 13 that allocate
    through libc malloc, together. The 13 are variants of upstream programs, so those programs enter the group twice,
    once per allocator. All of BEEBS's cost comes from the 13; upstream BEEBS allocates from its own bump allocator
    and never reaches the runtime's malloc.
  - The two controls (ctl) are not in any group.
- **Pre-registered checks: every prediction holds.**
  1. check= is one value across the three arms for each of the 15, equal to the bitstream-2 T3 run's.
  2. instret equals the bitstream-2 T3 run's within 0.01 % for every program and arm.
  3. All 45 program-pair Welch intervals overlap their bitstream-2 intervals. The largest point move is
     huffbench-libc, T3/T1 1.0049 against 0.9971.
  4. Each suite geomean lies within 0.005 of the value composed beforehand from the per-program estimates (largest
     difference beebs-libc T3/T1, 1.0273 against 1.0265).
- **Per program** (15 allocating, bitstream 3; "measurably" means the bootstrap interval excludes 1):
  - Lifetimes cost measurably in 8 of 15, the sglib and ctl programs on libc malloc, at 1.8–6.6 %.
  - The scrub costs measurably in 13 of 15, up to miniz-libc's ×2.18; miniz-libc's T3/T1 is 1.0009. By the Welch
    interval it is 12: rv8-primes's T2/T3 1.0065 has a Welch interval from 0.9993.
  - rv8-primes and rv8-qsort show no measurable T2/T1.
- **Reading.** Across the three suites the cost of temporal safety is 1.4 % on BEEBS, 2.5 % on RV8 and 0 on CoreMark.
  The scrub carries most of it: RV8's lifetimes cost nothing, and BEEBS's scrub is 1.0 % against 0.4 % for lifetimes.
  The cost exists only where a program calls the runtime's malloc/free in its timed region.

## R-62 and R-63 fixed on silicon at N=2, with every bitstream-2 regression reading unchanged (caplifive_vp2c_e7af48457, both boards, 2026-10-27)

- **The bitstream.** capstone-ariane e7af48457 is bitstream 2 (dcc6daf6e) plus the divider's new normaliser
  (`core/fpu_div_sqrt_fix/norm_div_sqrt_mvp.sv`). Outside verif/ nothing else changes, and the memory map is identical.
  - It was sealed with sha256 d6ed97b6…b423b and graded by the rtl lane: 0 loops, 0 routing errors, WNS −10.047
    against bitstream 2's −9.790.
  - From the synthesis artifact synth-e7af48457-exit0.tar.gz (sha256 48c5596b21ed…2effec), read in its reports: TNS
    −44,010.926 ns over 13,396 of 188,701 endpoints, WHS +0.029; placed 169,061 LUT and 63,647 FF; 215,406 of 215,406
    routable nets fully routed, 0 with routing errors.
  - Both boards were flashed on the lead's word, and each read `caplifive_vp2c_e7af48457.bit` back from nv_bitstream_name.
  - R-64, R-65 and R-66 remain in this bitstream.
- **R-62 is fixed on silicon.** The rtl lane's fp-all bare image (512 fdiv.d and 512 fsqrt.d cases against
  correctly rounded results) reads 0 fdiv and 0 fsqrt misses on both boards.
  - That is its pre-registered bitstream-3 vector exactly. Bitstream 2 read 23 and 19 results one ulp low.
- **R-63 is fixed on silicon.** The fp-rm image (1/3, −1/3 and sqrt(2) under all five rounding modes) reads the
  fixed-RTL vector on both boards. RDN, RUP and RMM are correctly rounded, where bitstream 2 exchanged RDN and RUP and
  truncated under RMM.
- **N=2:** both images' recorder lines are byte-identical across the two boards.
- **Nothing else moved.** Every bitstream-2 reading repeated exactly on both boards:
  - s23 (SR 25, re-arm 14) and va-alloc (the 18-bit-index vector);
  - Tier 1: rungs 0 0 0 1, the same VM exits, and CAPSTONE_VM_STATS identical to bitstream 2's;
  - hold 100000, high_water 105,569 of 262,144;
  - R-61 and R-61 arming on the fixed vectors;
  - all six images of the R-58 / R-59 / Q-24 kit.
- **The bug corpus reads as on bitstream 2** (2026-10-28, pre-registered at vp2-tier12 7ef0107888b7 and
  90227d3792f0):
  - postgres sql0 9 of 9 and pg-pools 9 of 9;
  - cpython lt1 32 of 32, with the ten capacity cells CAUGHT at their declared sites;
  - cpython lt0 31 of 32. The one difference is case 01's Q-31 cause (4 where QEMU reads 24), as on bitstream 2.
  - The 23-arm re-read (pre-registered at f1cb1f9d347c): every cell equal to the bitstream-2 batch references
    except sq0d's three Q-31 cells (19 and 20 cause 4, 22 cause 13, where QEMU reads 24), as on bitstream 2.
  - The second wave (pre-registered at 2e0bde4ca772), each as on bitstream 2:
    - mruby stock and Sublet 23 of 23 each; perl stock and Sublet 11 of 11 each;
    - the new arms (xlang, plane, capi) as predicted;
    - Juliet temporal census 729 of 735, only rand-driven `_12` draws differing, and seeded 56 of 56;
    - Juliet spatial 1513 of 1513.
  - httpd (pre-registered at efe7a1c36a32) at N=2 across the boards: malloc 9 of 9 MISSED, nested pools 9 of 9 CAUGHT
    (cause 25 in read_probe). Every cell is as the reference, and board 2 is 0 different from board 1.
  - Every arm of bitstream 2's corpus pass now reads the same on bitstream 3. Not re-run on bitstream 3:
    - the Juliet spatial remainder, which stopped on silicon by the lead's decision;
    - bitstream 2's single-case variants and investigation runs (the pb08 fill pair, the capacity-cell replays, and the
      census, misal and uaf-repeat runs).
  - The fdiv/fsqrt fix changes no verdict, attribution, cause, symbol or offset in these arms. Readings are 0.
  - Records: `records/b3bs-sql0-b2`, `b3bs-cpy-lt1-b1`, `b3bs-cpy-lt0-b2`, `b3bs-pg-pools-b1`, `b3bs-reread-b1`/`-b2`,
    `b3bs-mp-b1`, `b3bs-newarms-b2`, `b3bs-juliet-temporal-b1`, `b3bs-juliet-spatial-b2`, `b3bs-httpd-b1` and
    `b3bs-httpd-n2-b2`.
- The perf consequence (ludcmp, st and minver now correct) is the section above, "ludcmp, st and minver on
  bitstream 3".
- Records: `capstone/tests/rtl-smoke/vp2-kit-2026-10-17/tier3-smoke/records/bs3-e7af48457-b1` and `-b2`, and
  `bs3-perf-b3k1-b2`. Pre-registered on vp2-tier12 at 1c58f863f1d7 (amended at 5c758b0cfbab and 4820b8fcd219); result
  2f6c97ffd6d5.

## The per-access lifetime check on silicon: what removing it saves per shape, and the ObjBounds bitstream's identity read by value (caplifive_vp2c_603528b8b against caplifive_vp2c_e7af48457, board 2, 2026-10-30/31)

The ObjBounds bitstream (capstone-ariane objbounds-b 603528b8b) is bitstream 3 with no lifetime verdict on capability
loads, stores and fetches. The DYN unit's node query on LDC/STC is also removed. Every other check is bitstream 3's.
It is the perf ladder's ObjBounds rung. The full design and the gates are in `docs/plans/2026-10-30-objbounds-variant.md`,
and the kit is `capstone/tests/rtl-smoke/objb-bare-2026-10-30`. Both arms ran the same images on board 2, and every
reading was graded by value against the kit's PREREG (pre-registered at land/rtl-objb beb5384abb3b, 177c6fd9f6e9 and
a6c75c1f0343).

- **Cost by shape, silicon cycles**, bitstream 3 → ObjBounds:

  | shape | bitstream 3 | ObjBounds | ratio |
  |---|---|---|---|
  | 4,096 plain ld through one capability | 16,535 | 16,535 | 1.000 |
  | 64-node ldc pointer chase | 9,262 | 5,163 | 0.557 |
  | 1,024-node ldc pointer chase | 94,864 | 76,125 | 0.802 |
  | 64 nodes after a flush, pass 1 / pass 2 | 622 / 634 | 389 / 391 | 0.625 / 0.617 |
  | churn over 1,024 objects | 203,210 | 203,722 | 1.003 |
  | churn, two passes | 190,224 | 136,745 | 0.719 |
  | 1,024 ldc, one resident node | 9,232 | 5,131 | 0.556 |
  | 1,024 stc, one resident node | 11,269 | 6,153 | 0.546 |

  - Every shape reads as pre-registered: the two "equal" shapes are within 1 %, and the seven "lower" shapes are
    lower.
  - On one resident node the check costs 4.00 cycles per LDC and 5.00 per STC.
- **Identity, by value.**
  - The hash-identical stale-access image takes cause 25 at all six stale accesses on bitstream 3. On ObjBounds it
    reads 0 at all six, and a stale store lands (0x3333). The witness image reads a second one landed (0x2222).
  - The witness image adds TIGHTEN, whose node query ObjBounds keeps, on each revoked node. It reads 25 on all three
    and 0 on a live control node, so the revocations took effect and only the per-access check is gone.
  - A revoked PC capability completes on ObjBounds. On bitstream 3 it faults in its own trap handler and never returns.
- **Do not cite:**
  - These are microbenchmark shapes, not program costs. The ladder's ObjLife / ObjBounds figure comes from the
    runtime lane's main kits and is reported separately.
  - It is N=1, board 2 only.
  - The simulated ratios (memory delay 12) are patterns, not silicon values.

## The microbenchmark ladder on silicon: Plain, Caps, ObjBounds, MapLife, ObjLife on the 103 programs, and what temporal safety costs (caplifive_vp2c_e7af48457 and caplifive_vp2c_603528b8b, both boards, 2026-10-30/31)

Five configurations of the same 103 programs (BEEBS 80 + 13 on libc malloc, RV8 7, CoreMark, two controls), each
pre-registered before its boots.
- **Plain.** The programs as plain RISC-V Linux processes, counted with user-mode rdcycle/rdinstret. 6 boots, board 1,
  bitstream 3.
- **Caps.** The Capstone build with an allocator that returns its group's authority, so there are no per-object
  bounds. 7 boots, board 1, bitstream 3.
- **ObjBounds.** MapLife's images on bitstream 3 without the per-access lifetime check. 7 boots, board 2.
- **MapLife (T1) and ObjLife (T3).** The bitstream-3 campaign records, and the same arms inside every Plain and Caps
  boot.

Every boot is VALID by its own gate. Record: `capstone/benchmarks/virtual/results/2026-10-31-ladder/`. Analysis:
`ladder.py`, committed before any cross-bitstream ratio was read.

Cycles per timed iteration, geomean of per-program ratios (two-level bootstrap intervals within ±0.3 points):

| group (programs) | MapLife / Caps | ObjLife / MapLife | MapLife / ObjBounds | ObjLife / ObjBounds | ObjLife / Plain (raw) |
|---|---|---|---|---|---|
| BEEBS upstream (80) | 0.9996 | 1.0001 | 1.0992 | 1.0993 | 1.554 (1.408), 61 programs |
| BEEBS -libc (13) | 1.0032 | 1.0273 | 1.0604 | 1.0893 | 3.333 (2.916), 11 |
| RV8 (7) | 0.9998 | 0.9999 | 1.0438 | 1.0437 | 1.296 (1.105), 5 |
| CoreMark | 0.9997 | 1.0004 | 1.2743 | 1.2748 | 2.061 (1.868) |
| allocation-heavy (8) | 1.0045 | 1.0440 | 1.0509 | 1.0972 | 7.38 (6.63), 6 |

- **Per-object bounds in the allocator (MapLife / Caps) cost nothing measurable.** No program is above 1.02.
- **Per-object lifetimes (ObjLife / MapLife)** cost 0 where the timed region does not allocate, and 4.4 % on the 8
  programs that allocate at least 1,400 times per iteration. This is unchanged from the T3 records.
- **The hardware lifetime check is most of what temporal safety costs.**
  - MapLife / ObjBounds compares the same images, with instret equal within 0.02 % on 101 of 101 programs.
  - The pre-registered bands were [1.000, 1.04] for most suites, so this is a miss.
  - Controls: MapLife against MapLife across boards and days reads 1.000; board 2 alone reads BEEBS 1.098 over 41
    programs.
- **The per-op cost is as measured on the bare kit** (entry above: 4.00 cycles per LDC, 5.00 per STC). The model
  missed the count: compiled code loads and stores capabilities through the stack (frame spills, store-then-reload
  pairs).
  - fibcall's workload is constant-folded, so an iteration is the harness frame: 2 STC + 2 LDC, 18 cycles predicted,
    18.09 measured.
  - crc: 36 predicted, 36.16 measured.
  - Per program the ratio runs from about 1.00 (rv8-sha512 1.0005) to 1.65 (sglib-listinsertsort), with 12 programs
    above 1.25.
- **ObjLife / Plain is the cost of Capstone as a whole.**
  - Plain is corrected for timer ticks with each boot's own probe. The raw ratio is lower, and the true
    interrupt-free ratio lies at or above the corrected one.
  - On the allocation-heavy programs Capstone executes 2.7-4.9 times Plain's instructions, at about twice the CPI.
- **Do not cite:**
  - **Plain's set-aside programs.** User-mode counters count the whole hart, so iterations in which another task ran
    are excluded in all three arms (Plain addendum 1). 23 programs are set aside, and the ObjLife / Plain column covers
    the rest.
  - **fibcall's and crc's ratios as fibonacci or CRC costs.** They measure call frames.
  - **A program's ratio as the check's cost alone.**
    - nettle-arcfour (0.979) and rv8-dhrystone (0.994) are slower without the check, with intervals excluding 1.
    - For arcfour, simulation explains it (`docs/plans/2026-10-30-objbounds-variant.md`, "The arcfour residual"). The
      loop is bound by the store-buffer drain, and the check's latency overlapped a wait that ObjBounds pays instead.
      The variant is still bitstream 3 minus the check.
    - The simulation reads +0.42 % on its memory model; silicon reads 2.1 %. dhrystone was not simulated.
    - An earlier version of this bullet read the two programs as the variant changing some other timing. That
      reading is withdrawn.
  - **ObjLife / ObjBounds as a single-board figure.** It is cross-board and cross-day (bitstream-3 records against
    board 2), with the controls above.
  - **25 MHz cycles.** DRAM is near in cycles, and a GHz part weighs stalls differently.

## The cached lifetime verdict on silicon: LDC 6.0 → 2.0, STC 8.0 → 3.0, the STC→LDC pair 17.0 → 8.0 cycles (caplifive_vp2c_1fc2cd5aa against caplifive_vp2c_e7af48457, board 2, and bitstream 3 on board 1, 2026-11-04)

**What C.5a is.** The bitstream is capstone-ariane 1fc2cd5aa: bitstream 3's checks, with one change and one fix.
- The change: LDC and STC take the LSU's cached lifetime verdict for rs1's node, where they used to query the
  revocation node on every access.
- The fix: R-67, in the PC tracker.
- The record is `docs/plans/2026-11-03-c5a-bitstream.md`.

**The kits.**
- `capstone/tests/rtl-smoke/slot-bare-2026-11-04` and the C.5a arms of `hpm-bare-2026-11-03` and
  `objb-bare-2026-10-30`.
- Each was pre-registered with vectors simulated from its own images before any C.5a boot.
- Each was graded by value; result lines are in spec-silicon f45274ebafe0.

- **Per op over the slot kit's bare loop** (cycles per iteration, 512 iterations):

  | op | bitstream 3, board 1 | bitstream 3, board 2 | C.5a, board 2 | C.5a sim |
  |---|---|---|---|---|
  | ldc (one resident node) | 6.01 | 6.01 | 2.03 | 2.08 |
  | stc | 8.01 | 8.01 | 3.02 | 3.44 |
  | stc; ldc through one stack slot | 16.97 | 16.97 | 8.01 | 8.42 |
  | the same pair, another slot | 16.97 | 16.97 | 8.01 | 8.42 |
  | sd; ld, same / other doubleword | 5.97 / 1.95 | 5.97 / 1.95 | 5.97 / 2.00 | 6.37 / 2.39 |

  - Bitstream 3 reads the same on both boards to within 3 cycles per 512-iteration run.
  - Every slot of every run sits 1-9 % under its simulated cycles. So on this kit the simulator predicts silicon, for
    both bitstreams.
- **The lifetime query's stall** (hpm kit, event 22; 256 ops):

  | image | bitstream 3 | ObjBounds | C.5a |
  |---|---|---|---|
  | hpm-3 (LDC) | 1,530 | 511 | 509 |
  | hpm-4 (STC) | 1,530 | 256 | 254 |

  C.5a removes it as ObjBounds does.
- **ObjBounds-kit shapes**, C.5a against bitstream 3:
  - pointer chase over 64 nodes: 0.557;
  - one resident node: ldc 0.560, stc 0.549;
  - a 1,024-node chase: 1.057;
  - 64 nodes after a flush, pass 1: 2.050. A verdict-cache miss costs more than the query it replaced, as predicted.
  - pass 2 of the same: 0.614.
  - plain loads and churn: equal within 0.3 %.
- **Do not cite:**
  - **As program costs.** These are microbenchmark shapes; SPEC on C.5a is a separate, later reading.
  - **As forwarding evidence.** The kit's forwarding bound is slot-1 − slot-2 (at most 2 cycles per same-slot pair on stage
    A, about 0 on C.5a), not the pair's total.
  - **RETRACTED 2026-11-05: "the isolated pair's 17.0 cycles is smaller than the 23-36 per pair estimated from compiled
    programs; the excess is not the pair's own cost".** The 23-36 divided the cycle drop by half the instret drop, which
    assumes a removed pair removes two instructions. devmk replaces each pair with one movc: a static census of imagick_r
    dev → devmk reads stc −17,485, ldc −17,524, movc +17,514, net −17,756 instructions (recounted in the RTL lane from the
    runtime lane's two disassemblies). The corrected saving on bitstream 3 is about 13.7 cycles per pair on imagick
    (the runtime lane's 42.0 M cycles / 3.07 M pairs) and 14-18 across the runtime lane's eval set (imagick, gcc, xz) on bitstream 3. In simulation the imagick prologue shape's
    pair, measured against its movc twin, costs 18.91 on bitstream 3's tokens (stc-ldc-slot.S SL 17 − SL 18). **There is no
    excess over the pair's own cost.**
  - **The hpm counters as exact on C.5a.** l1d_miss read one more than pre-registered on every image with a data access
    (N = 1, open, see the C.5a record).

## The tag-overlap lever on synthesis: v6 and v6c gates, and v6c's routed build (board lane, apollo, 2026-11-14/15)

These are build records only; neither bitstream has been flashed or read on silicon. The keys, the predictions and
the sim gates are rtl's, in `capstone/docs/plans/2026-11-14-twc-reach.md` on llvm-capstone `land/rtl-twc-reach`:
the key set at 4b17ec214618 and 025d3e33c97b, v6c's pre-registration at 18a1cf1cc911, and the seal recorded at
250cbde98efc. Every run was under vivado-guard with a 40 GB cap.

- **Synthesis-only gates** against faa0ee83d's kept synth checkpoint. Every gating key passed on both.

  | key | v6, capstone-ariane e7f2ed8c8 | v6c, capstone-ariane 9fd9d2530 |
  |---|---|---|
  | mapping peak vs own XDC stage (limit +500 MB) | 5,030.1 = 5,002.2 + 27.9 MB | 5,036.8 = 5,008.9 + 27.9 MB |
  | Synth 8-326 on load_unit / wt_dcache / wt_axi_adapter / lrsc | 0 | 0 |
  | "Found timing loop" headers (ref 0) | 0 | 0 |
  | LUTLP-1 on the kept dcp (toy control 1) | 0 | 0 |
  | add_sources: axi_fix demux / vendored demux | 1 / 0 | 1 / 0 |
  | core i_cva6 LUT (±2,500) / family-excluded FF (±300) | −14 / −1 | −17 / −2 |

  - Record-only rows (sub-floor):
    - v6: xbar +19 LUT; lrsc +3; demux[0] +22, demux[1] −10; adapter −12 LUT / −2 FF; design 190,807 LUT (−6).
    - v6c: xbar +30 / +0; lrsc +3 / 0; demux[0] +25, demux[1] −5; design 190,835 (+22).
  - v6c's adapter row (5,466 LUT / 934 FF) equals eeb654104's exactly. Its source is byte-identical to eeb654104's.
  - v6 is a reading only, and rtl withdrew its full build. By rtl's one-variable sim arms, v6's adapter one-read rule
    costs cold-I$ code +7.2 % / +16.0 %. v6c is its successor.
  - An earlier v6 launch was stopped before synthesis on rtl's hold and gave no reading.
- **v6c full build (9fd9d2530): FULL BUILD PASS, 4 of 4 keys**, graded by grade_full.py against eeb654104's sealed F2
  build. The self-compare control gives PASS.
  - Routed clean: 0 errors, 241,644 of 241,644 nets fully routed.
  - check_timing loops: 0.
  - Placed congestion: level 4 (ref 4).
  - WNS: −9.107 ns against eeb654104's −12.229 (Δ +3.122). That is inside the ±3.74 ns null band, so it is not an
    improvement.
  - Reported, not graded:
    - TNS −77,207.266 over 23,259 of 228,428 endpoints (ref −187,724.094 over 42,923 of 227,629); WHS +0.041.
    - Placed 188,525 LUT (92.50 %, +430), 75,440 FF (+216), 50,685 slices (99.48 %).
  - The build: guard exit 0 in 1 h 18 min, peak RSS 30.25 GB. The in-flight loops-only gate passed, and the
    LUTLP-1 stop read 0 at synth and at opt.
  - Bitstream `caplifive_ids55-native-tagcache-mlp-fpieee-hpmreplay-dynbypass3-dtlb64-shrinkfix-ic32k-r72-stcnoclaim-twc16k-merge-f2-hpmtag-lrscfix-tagoverlap6c_9fd9d2530.bit`:
    - 11,443,722 B, sha256 `35e1fea57646c435400096f0b6bb2311e7c78f107d61e1cb0a3e78aebd496440`.
    - The tarball synth-9fd9d2530-exit0.tar.gz has sha256 `1d7cd82a6dac…a431b813`. Its .bit is cmp-identical, and
      its PROVENANCE HEAD is 9fd9d25305e3.
    - rtl recomputed the sha256 independently. The flash is the runtime lane's.
  - Post-route utilization_hier (Design State Routed), v6c against eeb654104, as LUT / FF:

    | instance | v6c | eeb654104 | Δ |
    |---|---:|---:|---:|
    | i_cva6 | 162,781 / 52,994 | 162,686 / 52,994 | +95 / 0 |
    | i_adapter (wt_axi_adapter) | 5,444 / 934 | 5,439 / 934 | +5 / 0 |
    | i_axi_xbar | 6,518 / 5,126 | 6,264 / 4,946 | +254 / +180 |
    | demux[0] | 1,342 / 803 | 826 / 749 | +516 / +54 |
    | demux[1] | 770 / 732 | 1,223 / 685 | −453 / +47 |
    | i_lrsc | 574 / 550 | 369 / 585 | +205 / −35 |

    eeb654104 predates both lrscfix and the axi_fix demux; its add_sources lists the vendored demux. So the xbar,
    demux and lrsc rows carry those changes as well as v6c's. All of them are below the ±2,500 per-module floor.

## The paged-table walker on synthesis: its synthesis-only gate and its routed build (d83d3a633 against v6c 9fd9d2530, board lane, apollo, 2026-11-15)

This section is recorded from the build (2026-11-15). Silicon readings of this bitstream, if any, are in the runtime
lane's Addenda 148-149 (spec-silicon, `capstone/ports/spec-cpu2017/results/2026-11-08-train/PREREG.md`). The keys, the
predictions and the board pre-registration are the RTL lane's, in `capstone/docs/plans/2026-11-15-sublet-phase1-paged-table.md` on llvm-capstone
`land/rtl-sublet-p1`:
- the synthesis-gate keys at 536c022d8611 and 028f8b181660;
- the board pre-registration at 2796b81618d8, pushed before the full build;
- the gate recorded at 95e7b885d9c1, and the seal at 3ce54954e255.

The reference G is v6c (capstone-ariane 9fd9d2530): its own synthesis-only gate for the gate, and its routed build
(WNS −9.107, the section above) for the full build. Every run was under vivado-guard: a 40 GB cap for synthesis, and
8-12 GB for the checkpoint probes.

- **The synthesis-only gate passed every gating key.**

  | key | d83d3a633 | G |
  |---|---|---|
  | mapping peak (G ± 500 MB) | 5,041.7 MB (+4.9) | 5,036.8 MB |
  | Synth 8-326 lines | 0 | 0 |
  | "Found timing loop" headers / LUTLP-1 (toy 1) / check_timing loops (toy 1) | 0 / 0 / 0 | 0 / 0 / 0 |
  | ex_stage LUT minus the walker's own (±2,500) | +673 | n/a |
  | core i_cva6 LUT minus the walker's own (±2,500) | −1,888 (core 162,403, −1,136) | 163,539 |
  | NEG / POS name controls | 0 / 1 | 0 / 1 |

  - The walker's own cells, by name (`pw_*` under ex_stage_i): 1,197 FF and 752 LUT, 0 RAM. The FF count is inside
    rtl's predicted 1.0-1.6 k. The LUT count is below the predicted 1.5-3 k; the prediction bands do not gate.
  - perf_counters moved +98 LUT / +6 FF, also outside its prediction and also not gating.
  - The design totals 189,693 LUT (−1,142).
  - rev_node moved −7,458 LUT and dyn_unit _spawn_0 +5,935, though neither module's source changed. The two net to
    −2,311, which reads as logic re-homed between those hierarchies.

- **The routed build: FULL BUILD FAIL, 3 of 4 keys.** The failed key is WNS, which is 0.33 ns outside the band.
  - Passed:
    - routing is clean: 0 errors, 0 unrouted, 241,265/241,265 nets routed;
    - placed congestion is level 4, against G's 4;
    - check_timing loops read 0.
  - Failed: WNS is −13.173 against −9.107 ± 3.74 (Δ −4.066).
  - Reported only:
    - placed LUT 187,368 (−1,157), FF 76,543 (+1,103), slices 50,800 / 99.71 % (+115);
    - router effective congestion max 5 against G's 4;
    - two Route 35-447 warnings against G's 0, where the router put completing the route ahead of timing;
    - design_analysis's initial estimated router congestion: North and South Long at level 6, over 20.3 % / 20.4 % of
      tiles, against G's worst, East Short at level 5 over 12.2 %;
    - TNS −201,219 against −77,207, and failing endpoints 47,712 against 23,259.
  - Identity: `caplifive_ids55-native-tagcache-mlp-fpieee-hpmreplay-dynbypass3-dtlb64-shrinkfix-ic32k-r72-stcnoclaim-twc16k-merge-f2-hpmtag-lrscfix-tagoverlap6c-pagedtbl_d83d3a633.bit`,
    11,443,722 B, sha256 `dc411e36fc5e68ae8e8ab5193abfdfd7fee85cfd299183f283b7cee83e4a1a40`. The tarball's .bit is
    byte-identical, and PROVENANCE HEAD is d83d3a633. Peak RSS was 27.39 GB.

- **Where the WNS went. The routed checkpoints were queried both ways; these readings are reported, not graded.**

  | path (by start and end pin) | on the walker build | on G |
  |---|---|---|
  | the walker build's worst: dom_switcher `cur_idx_q_reg[3]` → issue_read_operands `fu_data_q_reg[0][cap_data][cap_metadata_a][19]` | −13.173 ns, 111 levels; logic 8.40, net 44.86 ns | −8.032 ns, 114 levels; logic 9.25, net 38.70 ns |
  | G's worst: csr `cpmp_q_reg[9][comp_metadata][bounds][iE]_rep` → `fu_data_q_reg[0][cap_data][rd_metadata][23]` | −12.333 ns, 120 levels; logic 9.59, net 42.74 ns | −9.107 ns, 116 levels; logic 9.83, net 38.62 ns |
  | 500th-worst setup path | −11.136 ns | −7.303 ns |

  - On both paths the walker build carries 4-6 ns more net delay, at equal or lower logic delay. Logic depth went
    −3 levels on one path and +4 on the other, but logic delay fell on both.
  - The same comparison over each build's worst-20 families agrees: G's cpmp families read −12.84 to −12.91 on the
    walker build, and the walker build's cur_idx families read −8.43 to −8.53 on G.
  - The comparison by identical pins could not run. 148 of the walker path's 224 pins, and 155 of G's 234, do not
    exist by name in the other netlist, because synthesis numbers the LUTs differently. So the rows above match start
    and end pins, not cells.
  - **RETRACTED (2026-11-15): "0 of the 500 worst paths touch a walker cell" said nothing about walker logic.** Both
    counts matched cell names only: this lane's `ex_stage_i/...(pw_|rv_rd_res)` over the cells of each path, and the
    RTL lane's script over `worst_500_paths.rpt`, whose control (paths touching `fu_data_q`) reads 389. Neither had a
    walker-logic positive control. Searching the same report for the walker commit's new signal finds it:
    - **39 of the 500 worst paths run through `ex_stage_i/rev_node/rv_rd_res[data_rvalid]`.** That is the walker's new
      response view into rev_node (`core/ex_stage.sv:1657-1658` at d83d3a633; absent at 9fd9d2530), a net with fanout 129.
    - All 39 start at csr `cpmp_q_reg[5][comp_metadata][bounds][bE][1]` and pass the D$ port-2 controller. The net is
      driven by one LUT, `gen_rd_ports[2].i_wt_dcache_ctrl/revnode_rdfill_valid_q_i_1`, named for R-35's fill tap.
      By source, that net carries the walker's filter, `rv_rd_res.data_rvalid = (rev_mem_rd_res_i.data_rvalid &&
      !pw_own_rd_q) || pw_dead_rv_q` (`core/ex_stage.sv:1977` at d83d3a633). It hides the walker's own reads and injects
      the DEAD response. At 9fd9d2530, `rev_mem_rd_res_i` went to the unit unfiltered.
    - From the net, the paths run through rev_node's `_thread_3_event_counter` logic and end at `led_stretch_cnt_reg`
      (D or CE). Slack ranges from −11.370 to −11.142, at ranks 261-481.
    - G's worst 500 contain no `rv_rd_res`.
    - None of the 260 worst paths, including the WNS path and both families in the table, pass through it. So the
      net-delay reading above stands for the paths that set WNS. "No walker logic on the failing paths" does not.
  - **The walker's own paths have positive slack on the routed build:**
    - the D$ port-2 grant → `pw_slot_q`: +1.803 ns, 65 levels;
    - the worst path into any walker flop: +0.284 ns;
    - the worst path out of one: +3.160 ns;
    - the grant → R-35's fill taps: +10.812 ns, against G's +14.364.
  - The grant here means both of the arbiter's output copies, `rd_ack_q_i_1` and `vld_sel_q[1]_i_1`, with 43,072 and
    43,197 endpoints. They reach 85 walker flops and 74 of the 131 fill taps.
  - What this cannot separate: whether the walker's +1.1 k FF and their placement are what crowded these paths at
    99.7 % slices, or whether this is build-to-build noise. The documented null change moved WNS 3.7 ns. Telling
    them apart would take a second build of the same commit, which nobody has proposed.

- **A retraction from the gate's timing probe (lane-only, not previously on dev).** The gate's probe found the
  grant from the net at `rd_ack_q_reg/D`. That handle saw 9,733 endpoints on G and 5 on the trial, and reported no
  grant path to the fill taps or to the walker. Both conclusions were withdrawn the same day. From the arbiter's
  output nets the cone is about 43,000 endpoints and does reach the fill taps. The gate's grant readings are void;
  its readings through the ex_stage boundary pins stand.

## The record cache on synthesis: B5a's synthesis-only gate fails its mapping-memory key (6e82d7bd2 against P1 d83d3a633, board lane, apollo, 2026-11-17)

This section is recorded from the gate (2026-11-17). The keys are the RTL lane's, in
`capstone/docs/plans/2026-11-16-sublet-phase2-record-cache.md` on llvm-capstone `land/rtl-sublet-p2`:
- the pre-registration at 23d3a2ba2e01 and 1aab7c1aa017, pushed before the gate request;
- key 4 corrected at aa9f69edc9f6, before the gate ran (four HPM events, not one).

The reference is P1 (capstone-ariane d83d3a633), through its own synthesis-only gate (the section above). The run was
under vivado-guard with a 40 GB cap, and the checkpoint probes under 12 GB.

- **The gate FAILED key 1, so no full build was launched.** The pre-registration allows no retry.

  | key | 6e82d7bd2 | P1 |
  |---|---|---|
  | 1. peak at the Technology Mapping marker (P1 ± 500 MB) | **6,865.6 MB (+1,823.9): FAIL** | 5,041.7 MB |
  | Synth 8-326 lines | 0 | 0 |
  | 2. "Found timing loop" headers / LUTLP-1 (toy 1) / check_timing loops (toy 1) | 0 / 0 / 0: PASS | 0 / 0 / 0 |
  | 3. records in block RAM (both ways in the Block RAM mapping report, none in distributed RAM, core RAMB36-eq +4) | yes: PASS | n/a |
  | 4. core i_cva6 LUT minus the cache's own (±2,000) | +912 (core 165,786, +3,383): PASS | 162,403 |
  | NEG / POS / rc_live_q must-fire controls | 0 / 1 / 1 | 0 / 1 / 0 |

- **Where the extra memory appears.** Vivado's "peak" figure is a running maximum, so each phase was read from both
  logs (P1 → 6e82d7bd2):
  - after RTL Optimization Phase 1: 4,157.9 → 4,244.9 MB (+87);
  - after Constraint Validation: 5,013.8 → 6,837.7 MB (+1,824). This step spans XDC processing and the timing
    engine's initialisation, after elaboration and before any optimisation or mapping;
  - Technology Mapping itself: +8.0 MB on both.

  The key therefore reads a peak that was set before mapping started. What costs the 1.8 GB in that phase is not
  established. The guard's process-group RSS peaked at 26.17 GB, against 27.35 GB for P1's gate, so this was not a
  host-memory event.
- **The records are in block RAM.**
  - `g_rc_way[0].dat_mem_reg` and `g_rc_way[1].dat_mem_reg` each map to 256 x 128 (READ_FIRST), 2 RAMB36.
  - The tags map to `tag_mem_reg` 64 x 17 → RAM64X1S x 17 per way, 34 LUTRAMs in all, against a prediction of about 40.
- **The cache's own cells, by name** (`*/rc_*` and `*g_rc_way*` under ex_stage_i): 2,471 LUT, 897 FF and 4 RAMB36E.
  - The LUT count is above rtl's predicted 0.6-1.5 k; the FF count is inside its 0.7-1.2 k. The bands are reported, not
    gating.
  - ex_stage grew +5,647 LUT, which is +3,176 beyond the cache's own cells.
  - perf_counters moved +6 LUT and +0 FF.
  - The design totals 193,062 LUT (+3,369) and FF +829.
- **Timing, as a synthesis estimate on a 40 ns clock created for the probe (not graded).**
  - Design worst slack: 2.779 ns, against P1's 3.152.
  - From `rc_addr_q`: 13.195 ns, 76 levels, into the scoreboard's `mem_q ... [dom_switch_req][ra_data]`.
  - From the record RAMs: 16.322 ns.
  - Into `rc_live_q`: only its reset.
- **A diagnostic rerun of the same hash, pre-registered by the RTL lane (`land/rtl-sublet-p2` 03961967017c, before
  the run), reads H-RTL: the cost repeats on the same hash, so it is not an anomaly of the first run.** What in the
  RTL costs it is not established. The run was rc2-6e82d7bd2, on the same flow and guard.
  - Constraint Validation peaked at 6,839.7 MB, +2.0 against the first run's 6,837.7. The pre-registered band for
    H-RTL was ±50 MB; H-flow predicted about 5.0-5.1 GB.
  - Elaboration and Technology Mapping read 4,244.9 and 6,867.7 MB, so key 1 FAILS again (+1,826.0).
  - Keys 2-4 pass, and every number is identical to the first run.
  - Guard RSS peaked at 26.10 GB.
  - What follows, as pre-registered: key 1 reads a running peak set before mapping, and mapping itself adds 8 MB.
    Whether to re-key it is the lead's decision, and the full build waits for it.
  - **Status, 2026-11-17.** The lead chose to re-scope key 1 and build: key 1 is recorded as mis-scoped, not passed,
    and is replaced by growth across Technology Mapping itself of at most +500 MB, plus a whole-run peak inside the
    guard. The runtime lane had already launched the full build under a standing instruction, before that answer. It
    also launched the combined B5a + R-76 tree, capstone-ariane 7180a83b6, whose RTL differs from 6e82d7bd2 only in
    `core/csr_regfile.sv` (+7 lines).
    - The combined gate's key-2 probes, run with this lane's scripts, were read here from their own logs:
      check_timing loops 0 (toy 1) and LUTLP-1 0 (toy 1).
    - Both full builds are sealed on apollo. Their grades are the RTL lane's records (`land/rtl-sublet-p2`
      8c9e22649d4b and 87bd522f0eda), not restated here. The flash is the lead's decision.
- **A withdrawn reading (the RTL lane's, on its lane, c2f7a35f21b2).** The rerun was requested partly because the
  first run's `runme.log` appeared to lack its elaboration messages.
  - That was the stdout capture, not the run. Vivado's own `ariane_xilinx.vds` holds the whole elaboration: it ends
    at line 22,410 (P1: 22,365), with Synth 8-6157, 8-6155 and 8-294 at their 100-message caps, as on P1.
    `runme.log` lacks the `.vds` lines 57-21,951 as one block.
  - The same block is missing on the rerun (3,194 lines), and is not missing on P1. Why is not established. Both
    logs read the same memory peaks.
  - Synth 8-7128 (×22, "2 input Mux optimized to 1 input Mux") and 8-7156 (×18, "Variable shifter node is
    optimized using Range optimization") are real. They sit inside elaboration on both runs, at scoreboard.sv,
    capstone_rev_node.anvil.sv and ariane_pkg.sv, none of which the change touches, and P1 has none.

## The spatial-only core on silicon: step C against +Spatial on P1, seven SPEC rows (caplifive_…-pagedtbl-spatialonly-c_321af31a3, board 1, 2026-11-22)

The paper prints an estimate for a core without the lifetime hardware. This is the measurement.

- **The core:** step C (capstone-ariane spatial-only-c 321af31a3) is P1 with the lifetime table, walker and verdict
  cache removed. REVOKE and MREV become stubs and DROP is illegal.
  - Sealed by the board lane: sha256 7faf2a5fa513e783b64cd8448e924e7b7bbcabc84e81c30ac92e3b7ee79248e3, WNS +0.160 ns,
    routed clean, 179,707 LUT.
- **The images:** the paper's +Spatial images (FRCDKMSspa3). The monitor is 37ebb55 (CSC_SPATIAL_ONLY).
- **The kit:** bkit105. Its smoke waives probe 40's three revocation checks, which a core without lifetimes cannot
  pass by design (spec-silicon Addenda 211, 216-218).
- **Outcome:** spec-silicon ea546343f549, Addendum 223.
- **The boots:** each is clean, with smoke 9/9 and specdiff PASS.

| Row | Step C | +Spatial on P1 (3-run mean) | Δ | Step C against matched Plain |
|---|---|---|---|---|
| perlbench | 12,785.31 s | 12,834.43 | -0.38 % | +18.31 % |
| gcc train01 | 1,750.19 | 1,752.23 | -0.12 % | +18.75 % |
| mcf | 5,656.84 | 5,658.92 | -0.04 % | +16.07 % |
| lbm | 989.07 | 989.32 | -0.03 % | -1.48 % |
| nab | 691.68 | 691.72 | -0.01 % | +4.92 % |
| xz | 4,955.04 | 4,956.80 | -0.04 % | +5.81 % |
| imagick (convert) | 11.34 | 11.39 | -0.44 % | +6.88 % |

- Seven-row geometric mean against Plain: step C +9.66 %, against +Spatial on P1's +9.82 % on the same rows.
- x264 was not run, so there is no eight-row figure comparable to the paper's.
- Unused, the lifetime hardware costs at most 0.44 % on any of these rows, and 0.15 % in their geometric mean.
- N = 1 per row. The chain does not separate the hardware term from the no-op lifetime operations or from the
  monitor's CSCHECK emulation without its liveness walk.

## Line B on silicon: the arms, and what the 26-28 Nov readings establish (runtime lane, 2026-11-28)

**gcc is read on train only (the lead's rule, 2026-12-01).** Every Line B gcc row below ran SPEC's **test** input
(t1.c, about 3-6 s): the campaign's Full/+Spatial rows, the ports pairs, stage 2's gcc GO and the Line B/Plain row.
They stay as records of what ran and are **not readings of gcc**; no geometric mean below should be quoted with gcc test
in it. gcc on train01 (the paper's footing) for all three arms is pre-registered as b5b2-gcctrain-2026-12-01
(runtime/b5b2-linux 903690978afb). Without gcc: Full over +Spatial 1.0083 over seven stages (with gcc test: 1.0086);
Full and +Spatial over Plain 1.146 and 1.137 (with gcc test: 1.201 and 1.191).

Line B is the hardware Section 5 specifies. Its final seals, all sealed and graded by the board and rtl lanes:
- **Full** b42c8c644 (`caplifive_ids55-…-r80-r77_b42c8c644.bit`, sha256 6a09f34d50842e01…, clk_out1 WNS +0.605 ns,
  150,303 LUT), qualified by the silicon kits b5b2n 21/21, crevoke4b 16/16 and wapflu on two boards;
- **+Spatial** 14f2ef81a (b42c8c644 + CAPSTONE_SPATIAL_ONLY);
- **Plain** rvbase 8db8f9cda (`caplifive_rvbase-matched-ic32k-dtlb64_8db8f9cda.bit`, sha256 efc3ab8abd5aa194…, the
  same 32 KiB 8-way L1D as Line B). **The Line B Plain arm has not booted yet** (pre-registered at runtime/b5b2-linux
  932491ce4360), so **no number below is "against Plain"**, and none replaces a Fig. 8 bar or a geomean.
- **Stage 2** N 796af23d9 (b42c8c644 + the CRVC decoder, WNS +1.796 ns, 149,891 LUT), a separate experiment, not an arm
  of the campaign.

Every Line B SPEC row below uses the **test** input, and perlbench is **makerand only** (spectest Amendment 5): the
paper's perlbench is makerand + test.pl and its gcc is train01, so no row here is on the paper's footing for those two.

## SPEC test campaign on Line B: Full against +Spatial on one board, the ports, and board constancy (b42c8c644 and 14f2ef81a, boards 1-3, 2026-11-26/28; INTERIM)

Pre-registration and results: runtime/b5b2-linux, kit b5b2-campaign-2026-11-26 (PREREG fec8d4357796 with Amendments
1-3; RESULTS cf82e5bc09b5, interim). Images on the final kernels (NO_HZ_IDLE at HZ=100) with the fast-rdtime firmware;
userland B5TL1. Times are the sum of up1 − up0 over each stage's SPEC-END lines; every row was graded from its
capture by the runtime lane (v2 grader PASS, every hash equal to the twin's; x264's log.dec carries timing).

**Full / +Spatial on board 1** (Phase A, order S F F S S F, three runs per seal; mean, range):

| stage | +Spatial 14f2ef81a | Full b42c8c644 | Full against +Spatial |
|---|---|---|---|
| imagick | 11.197 s (0.03) | 11.213 (0.01) | +0.15 % |
| gcc (t1.c) | 5.490 (0.00) | 5.547 (0.01) | +1.03 % |
| perlbench (makerand) | 279.420 (1.21) | 277.610 (2.42) | −0.65 %, inside the larger range |
| mcf | 6,033.17, 6,034.72 | 6,368.63 (N=1) | +5.5 % |
| lbm / nab / xz | 1,014.74, 1,014.66 / 723.93, 723.88 / 4,690.35, 4,691.05 | 1,015.96 / 727.45 / 4,692.99 (N=1) | +0.12 % / +0.49 % / +0.05 % |

- The long-stage rows are N = 2 (+Spatial) and N = 1 (Full) so far; Phase B is still running.
- **The qualification perl gap is not reproduced:** the qualification rows read +Spatial 293.96 s against Full
  282.94 s (11.02 s); on one board at N = 3 the difference is 1.81 s, inside the noise.
- rtl's prediction "+Spatial no slower than Full on every stage" (P3) holds on imagick, gcc and the long stages read
  so far, and is neither shown nor refuted on perlbench.

**The ports pairs on board 2** (Full, three runs each):

| image | runs | against stock |
|---|---|---|
| gcc t1.c, port v1 (all-abc-bm-ls-tfl-phi) | 5.83, 5.83, 5.83 against 5.56, 5.55, 5.54 | +5.05 % |
| gcc t1.c, port v2 (fail-stop CRENEW) | 5.84, 5.82, 5.82 against 5.56, 5.55, 5.55 | +4.92 % |
| perlbench makerand, perl-full (heads, bodies, HE, op slabs) | 278.61, 278.55, 280.42 against 277.87, 276.92, 277.10 | +0.68 % |

These are not the paper's dashed bars: different ports and different inputs (t1.c, makerand), and no Plain.

**Board constancy** (the same CF image on three boards): lbm 0.058 %, nab 0.007 %, xz 0.060 %, mcf 0.040 % (max −
min), gcc and perlbench within 0.11 % between boards 1 and 2.

**RETRACTED 2026-11-28: "x264 PASS 7/7" is not a correct-output verdict on any Capstone arm.** The encoded stream
`BuckBunny_New.264` that every Capstone x264 writes is a malformed H.264 bitstream, and the grader's reference hash for
it (X264_REF, grade-spec-chain-v2.py b976d288) was itself produced by that defect, so every row matched a broken
reference.
- **The defect** (compiler lane, read at source by the runtime lane): x264's `common/osdep.h:231` defines
  `WORD_SIZE sizeof(void*)`, which is 16 on capstone64, while the bit writer's accumulator `intptr_t cur_bits` is 8
  bytes. `bs_init` then sets up to 128 bits in a 64-bit accumulator, `bs_write` takes the `WORD_SIZE != 8` path
  (`common/bs.h:84`, `:115`), and bits are lost from the first header on.
- **The evidence:** a 1-frame `--qp` encode on the twin. B5TL1's SPS reads `67 00 00 40 …` (profile_idc 0, not a
  profile) where Plain's reads `67 64 00 1f …` (High, level 3.1), and SPEC's own JM decoder (ldecod) rejects B5TL1's
  stream with exit status 244 while it decodes Plain's (compiler c4/kernels/ktest/QPDEC1.log). That the full
  156-frame test stream also fails to decode is predicted by the same mechanism and **not yet shown**.
- **The candidate fix, tested in isolation (compiler lane, origin/compiler/stage2-trap-spec 3e49b494644c,
  tests/x264-word-size/FULL-STREAM.md; read at source by the runtime lane):** with `WORD_SIZE = sizeof(intptr_t)` in
  osdep.h (36 objects recompiled, x264_r.strip.dom 0dcbce43a7be0d65), B5TL1's x264 writes the full 156-frame test
  stream **byte-identical to the Plain-matched x264's** (fe7092b29993f6e5): eddbb3318627f3b0…, 2,116,664 B, both on
  the twin in one boot. That stream decodes completely and exactly: SPEC's JM decoder and x264, built natively from
  SPEC's own sources, first reproduce the twin's input (c3a3d3e2…) and the twin's stream (eddbb331…) by sha256; the
  native decode reads rc 0, 156 frames, and with upstream's `--dump-yuv` every decoded frame equals the encoder's
  deblocked reconstruction (4d22a3c20074d3a5 on both sides; shifted-frame pairs read unequal, so the compare can
  fail). The twin's own decodes are void (its RAM filesystem filled after 133 and 135 frames). **Not shown:** B5TL1's
  own decoder reading the stream to the end, the unpatched stream's decode beyond its first header, and the fix's
  time effect. Nothing is applied to any campaign image; that is the lead's decision.
- **What still holds:** gen and run rc 0, and x264's reconstructed frames (frame_0/50/100/150/155.yuv and BuckBunny.yuv)
  equal to the reference: SPEC's own validation compares only those. The encoder's decisions are the same; only the
  bit writer differs.
- **What it changes:** Capstone x264 runs a different bit-writer path from Plain's, so x264's times are not the same
  work in that writer, and its output is invalid. Whether to patch the port (WORD_SIZE = sizeof(intptr_t)), report the
  stream as invalid, or drop the row is the lead's decision. The paper's x264 rows (P1, capstone64 too) are exposed to
  the same defect; that is for the lead.

**x264 (test)**, run phase, Full b42c8c644: 32,816.41 s (board 2), 32,838.90 s (board 3); +Spatial 32,732.00 s
(board 1). The qualification rows on the bring-up kernel (spectest 9ce3a72c6e76) read 33,839.95-33,881.05 s.

**What this does not establish:** any overhead against Plain; anything on perlbench's full test or gcc's train01;
intervals beyond the range at N = 3. The paper's "two runs differ by at most 0.1 %" does not hold for perlbench on
Line B (Full's three runs span 0.87 %; code placement alone moves it 4.1 %, next entry).

## Code placement alone moves perlbench 11.38 s on b42c8c644 (compiler lane, board 2, 2026-11-27)

stage2-placement-b42 (compiler/stage2-trap-spec, RESULTS c89f177d0403; read from the seven captures by the runtime
lane): LSHOFFL's own objects relinked five ways, every relink equal to LSHOFFL in twin instructions (±0.001 %) on the
stages read, outputs equal on all seven boots.
- perlbench makerand: 269.79-281.17 s over the arms that pass the twin rule, **11.38 s (4.1 %)**; the same image
  twice reads 279.16 and 277.58 s. Over LSHOFFL and the three pure pad arms alone the spread is 3.47 s.
- nab 2.21 s; gcc 0.00 s; imagick 0.05 s.
- **Consequence:** a perlbench or nab difference smaller than this between two different links is not attributable to
  the change under test. It is why LSRH (+1.27 % perlbench) and Zcb (+0.41 %) were found indistinguishable from
  placement, and why stage 2's perlbench threshold sits at about 5 %.

## Stage 2 (compressed capability instructions, CRVC) on silicon: GO on gcc alone (seal N 796af23d9, board 2, 2026-11-27/28)

stage2-crvc-board (compiler/stage2-trap-spec, RESULTS 30a2f27261b8, addenda 249d7eeb8d65 and 85423e54ba4a; times
re-read from the captures by the runtime lane). On N, three OFF (stock natives) and three ON (CRVC natives) boots,
alternating, under kernel K and the sbi-crvc firmware:

| stage | OFF | ON | Δ |
|---|---|---|---|
| gcc t1.c | 5.56, 5.56, 5.55 | 5.47, 5.46, 5.47 | −0.090 s (−1.62 %), every ON boot at least 8 ticks below every OFF boot |
| perlbench makerand | 276.18, 277.35, 277.10 | 277.03, 277.31, 277.15 | +0.29 s (+0.10 %) |
| nab | 728.39, 728.23, 728.31 | 728.19, 728.21, 728.08 | −0.15 s, flat |
| imagick | 11.24-11.25 | 11.22-11.25 | flat |

- The twin's fetch-byte saving was 9.07 % on gcc and 17.3 % on perlbench, so silicon realises about 18 % of it on gcc
  and none on perlbench.
- **The seal's own cost on perlbench is not detected:** +1.26 s (+0.46 %) against an allowance of 3.26 s that is the
  K reference's own range (one K boot read 273.57 s, two more 276.61 and 276.67); +0.24 s without that boot.
- Outputs equal on every boot (checked by the runtime lane with a positive control); the firmware's misaligned
  redirect fired as designed on every N boot.
- **Not established:** lbm, mcf, xz and x264 were never built for the mode (an x264 bracket on N is planned); N has
  not run the silicon kits that qualified b42c8c644. **Decision (Line B plan, 8880ecd564ea): stage 2 does not
  replace b42c8c644 in this campaign.**
- **For the paper (the lead, 2026-12-01):** stage 2 is reported as a separate result on its own seal, and every test is
  re-measured on it later, when there is time. **Caveat:** its only positive reading is gcc on t1.c, the test input,
  and under the lead's rule gcc is read on train01 only. So stage 2 has no positive reading on the paper's footing
  until gcc train01 runs on N.

**gcc train01 on N: GO (board 2, 2026-12-03; compiler lane, tests/stage2-crvc-gtr, PREREG f9b8534e2763, Amendment 1
c69e5851e053, RESULTS 03f9ceb46c7b; read from the seven captures independently of the board lane's grader).** The same
arm pair (LSHOFFL against CRVCBN), kernel K and sbi-crvc firmware, with gcc's train01 stage in place of t1.c:

| stage | OFF | ON | Δ |
|---|---|---|---|
| gcc train01 | 1,928.42, 1,927.23, 1,927.07 | 1,885.25, 1,885.52, 1,885.01 | **−42.31 s (−2.195 %)**, every ON boot at least 41.5 s below every OFF boot |
| imagick | 11.23-11.24 | 11.23 | −0.003 s, flat; its val drift control 0.003 s, within 0.040 s |

- Every gcc .s equals SPEC's train01 reference on all seven boots. The prediction was GO, with −Δ / mean(OFF) in
  [1.0 %, 3.5 %].
- **The seal control:** mean(OFF on N) is −0.447 s (−0.023 %) against K0, one LSHOFFL boot on b42c8c644 (1,928.02 s).
- **This replaces the Caveat above:** stage 2's gcc reading now stands on the paper's footing.
  - It reads "CRVC, its layout included": CRVCB's gcc is a different link from LSHOFFL's, and gcc was never relinked on
    train01 (on t1.c the placement band on gcc was 0.00 s).
  - The fetch saving on Line B's train01 was not measured, so the share of it that silicon realises is not computed.
  - N has still not run the qualification kits.

## The record cache's last open lever, LB 1024x8 on mcf: NO BUILD on silicon's own tick positions (b42c8c644, board 2, 2026-11-27)

Runtime lane kit b5b2-ticklog-2026-11-27 (runtime/b5b2-linux: PREREG 28cdc156a874, Amendment 1 340a17e4b463,
RESULTS b341d69fcca6); rtl's verdict at dev a7038b49974f.
- A per-tick log in the kernel and the firmware (cycles, instructions and L1D misses per timer interrupt, the kernel's
  and the M-mode path's share subtracted) recorded where silicon's ticks fall in mcf's test run: 664,521 ticks in
  6,647.43 s, every control PASS.
- Silicon's ticks are far from uniform in instructions: 47.6 % of the program's instructions run in ticks at ≥ 1.8x
  the mean, with a slow peak at CPI 10-15.
- Re-placing the twin trace's flushes at silicon's positions: **n = 7,493,273 removed misses, 5.45x under the build
  line**, 0.183 % of 165.03 G even if every one is cold. That decides the **verdict-cache line buffer (LB 1024x8)**
  on mcf only; it is NO BUILD on the qualification kernel's M-mode tick positions.
- **RETRACTED (2026-12-03): "with all three record-cache levers … NO BUILD, Line B has no record-cache hardware".**
  - The model's own README at the same commit says the opposite: "RC stays UNDECIDED" (tools/record-cache-model/
    README.md:247, :407), and "RC is BUILD or UNDECIDED, never NO BUILD, at this run time" (:218-221). a7038b49974f's
    subject line ends "RC stays UNDECIDED".
  - The recorded reason for not building RC is ownership: no lane owns a proven upper bound on RC's miss cost
    (plans/2026-11-25-line-b-final-campaign.md:231-232). That is not a measurement.
  - So: Line B carries no record cache because none was built. That RC is useless is NOT established. The gcc and perl
    verdicts were read on gcc test (t1.c) and perl makerand, not on the paper's train01 and full-test inputs.
  - The LB verdict above is also scoped to M-mode ticks that flush the verdict cache. With kernel-side Sstc those
    flushes may go, which the model has not evaluated.
  - Found by an independent audit of the dropped levers (runtime lane, 2026-12-03).
- L1D misses of mcf's program in that window: 3,892,614,646 (all D$ ports, PTW and the lifetime unit's included).

## Hardware cost on Line B, from the sealed builds' routed reports (rtl and board lanes, 2026-11-26)

docs/plans/2026-11-26-hw-cost-lineb.md (dev 26801c60085d), by the paper's per-module assignment rule:

| | Plain 8db8f9cda | Full b42c8c644 | +Spatial 14f2ef81a |
|---|---|---|---|
| core LUT | 46,968 | 124,710 (**2.655x**) | 115,401 (**2.457x**) |
| core FF | 20,684 | 46,047 (2.226x) | 41,461 (2.004x) |
| RAMB36 / RAMB18 | 50 / 0 | 100 / 2 | 100 / 2 |

- Supersedes Table 4's P1 ratios (3.44x core LUT) for Line B. The spatial-only bound the paper estimated is now a
  measurement. The switcher row is gone (no instance on Line B) and the CSR file is no longer a mixed cost.
- There is no record-cache column on Line B (previous entry).

## Line B against Plain, first readings: Full +20 % and +Spatial +19 % in geometric mean on test inputs, against the paper's +8.7 % and +7.5 % on P1 (rvbase 8db8f9cda against b42c8c644 and 14f2ef81a, 2026-11-28/30; INTERIM)

Plain arm: kit b5b2-plain-campaign-2026-11-28 (runtime/b5b2-linux, PREREG 932491ce4360, Amendments 1-3). Plain-matched
natives (B5TL1's pair by the lead's train rule), the Plain kernel (Linux 6.1, NO_HZ_IDLE at HZ=100, no Capstone series),
stock OpenSBI with FW_FAST_RDTIME, the campaign's own overlays with only the natives replaced. Board 2, every boot read
and graded at source; every hash equal to the Plain twin replay's (x264's log.dec, timing, excluded). The Plain
grader reads x264 MISS because its X264_REF is the malformed Capstone stream; Plain's stream
(eddbb331) equals the Plain twin's, and it is valid H.264: it is the stream the fixed Capstone x264 also writes, and
it decodes completely and exactly (3e49b494644c, the x264 retraction above). Full and +Spatial are the campaign's means (previous
entries). **N is 3 for the short stages, 2 for g1b's four and 1 for x264**; board 1's three long boots on rvbase read
nothing and rerun on board 2. Their cause was board 1's console host losing its Wi-Fi, not rvbase (ISSUES I-18,
retraction of 2026-12-01).

| stage (test input) | Plain s | Full / Plain | +Spatial / Plain | paper P1 Full / Plain |
|---|---|---|---|---|
| gcc (t1.c; the paper: train01) | 3.333 | 1.664 | 1.647 | 1.201 (train01) |
| imagick | 9.723 | 1.153 | 1.152 | 1.076 |
| perlbench (makerand; the paper: + test.pl) | 230.43 | 1.205 | 1.213 | 1.210 (full test) |
| lbm | 960.03 | 1.058 | 1.057 | 0.985 |
| nab | 628.34 | 1.158 | 1.152 | 1.053 |
| xz | 4,415.17 | 1.063 | 1.062 | 1.058 |
| mcf | 4,641.29 | 1.372 | 1.300 | 1.219 |
| x264 (run; x264w, N = 3 per seal, updated 2026-12-03) | 31,371.50 | 1.045 | 1.042 | 0.928 |
| **perlbench, the paper's full test (makerand + test.pl; N = 3 per arm, added 2026-12-03)** | 9,987.33 | **1.371** | **1.325** | 1.210 (full test) |
| **geometric mean, eight stages incl. gcc test (not a reading: gcc is train only)** | | 1.201 | 1.191 | 1.087 |
| **geometric mean, seven stages without gcc** (perlbench as makerand) | | **1.146** | **1.137** | |
| **geometric mean, seven stages without gcc, perlbench on the paper's full test** | | **1.167** | **1.151** | |

- **Update 2026-12-03:**
  - **x264** is now x264w at N = 3 per seal: Full 32,792.56 s and +Spatial 32,675.18 s (the compiler lane, dev
    38fbe5f5424a, aa3061c2bd19).
  - **perlbench on the paper's full test** (the nested lane, nested-workloads 9f6d4b4fb6cc,
    tests/perl-fulltest/results-board.txt): Full 13,689.40 s, +Spatial 13,230.42 s, Plain 9,987.33 s, N = 3 each,
    spreads 0.20 / 0.04 / 0.13 %. The protected arms' test.out differs from SPEC's only at the leaky-magic.t lines,
    with one cause-28 `.perl-native` fault in each run; Plain's equals SPEC's.
  - **With perlbench on its paper input, the seven-stage geomeans are Full 1.167 and +Spatial 1.151.** With makerand
    in that row they are 1.146 and 1.137, as before.
- **On the paper's footing for the seven stages other than gcc, with perlbench as makerand:** Full 1.146, +Spatial
  1.137. Without x264 too (its
  Capstone encode is malformed, previous entries): 1.164 and 1.153.
- **Where the difference from P1 sits, by row:** Line B's Plain is faster than P1's Plain (lbm −4.4 %, mcf −4.8 %, nab
  −4.7 %, xz −5.7 %, x264 −5.1 %, imagick −8.3 %; P1 Plain ran with live 100 Hz ticks and stock OpenSBI v1.3; corrected 2026-12-01: its kernel was K2N, Linux 6.4.14 NO_HZ_IDLE HZ=100, not a bring-up kernel), and
  Line B's Full is slower than P1's Full on mcf (+7.1 %), x264 (+7.0 %), nab (+4.8 %) and lbm (+2.7 %), faster on xz
  (−5.3 %) and imagick (−1.6 %). Not attributed: the core (Sublet format, the walker, the trap route), the trap-route
  kernel, and the Plain arm's own changes are all candidates. **Partly attributed 2026-12-01, next entries:** the Line B split (b5b2-attrib) and the P1 tick asymmetry; the rest is open.
- **+Spatial's cost here is a separate seal's** (14f2ef81a, the spatial-only core), not P1's software arm.
- **Final N (2026-12-01, kit RESULTS 5faf2c9c36b8).** plm4 on board 2 brought x264 and g1b's four stages to N = 3 (x264
  31,375.59 s, range 8.80). No ratio moved by more than 0.0005: Full 1.146 and +Spatial 1.137 over the seven stages
  without gcc. The INTERIM in this heading refers to N, which is now final; the attribution is in the entries below.
- **Does not establish:** any row on the paper's footing for gcc (train01) or perlbench (full test); intervals; the
  long Plain rows at N = 3. It is the first reading, and its size is a finding to attribute before any paper number
  moves.

## Revocation cost on Line B's final core: CREVOKE of 100,000 and 450,000 records, 70-71 cycles per node contiguous and 107-108 scattered, about 2.2x and 2.8x P1's; interruptible under a 100 Hz timer at the same cost (b42c8c644, board 3, 2026-11-30; N = 1)

Kit crevcost-bare-2026-11-28 (rtl lane; PREREG land/rtl-crevcost-kit bed655bf6dd5, Amendment 1 ce3991a12b9c; landed on
dev a0c33d16b2a3), session cc-b3-20261130T0741 (board/meas-pw 40e2fef41d9c): 15 bare images, all read, b42c8c644 read
back before and after. Graded by rtl from the raw captures (ALL PASS) and re-graded by the runtime lane with the same
grader from dev: identical output, and its self-test fires on its three negatives (a scattered run with too few walks,
a timer arm with no trap at the site, an empty session).

| run | image (sha16) | cycles | per node | time at 25 MHz | P1, the paper |
|---|---|---:|---:|---:|---:|
| contiguous 100,000 | cde30a06ba7ccff7 | 7,043,527 | 70.4 | 0.282 s | 32 per object, 129 ms |
| scattered 100,000 | 3c4c04f643e90165 | 10,749,760 | 107.5 | 0.430 s | 39, 154 ms |
| contiguous 450,000 | 965b14471205b82b | 31,948,492 | 71.0 | 1.278 s | 0.58 s |
| scattered 450,000 | 66b2009b89507e05 | 48,685,914 | 108.2 | 1.947 s | 0.69 s |

- **Flat in N, as on P1,** at 2.2x (contiguous) and 2.8x (scattered) P1's per-node cost.
- **Mechanism (rtl, from the RTL):** Line B's CREVOKE scans forward to the run's end, then checks and releases backward in
  64-record chunks: 4.08 record accesses per node on every run (the grader's `acc`), where P1 walked once.
- **The layout is measured, not assumed:** scattered reads 3.03 record-TLB walks per node, contiguous 0.008 (HPM 29).
- **Interruptible:** with a 100 Hz M timer (images 72212dd74e8c5980, 7559c964c3914fea, d688bc1be083885a,
  4d9f12343308b62e) the four runs restart 17, 29, 77 and 131 times. Each leaves the same table as its uninterrupted
  twin (the p14 checksums pair), and each costs within 0.1 % of it, in both signs.
- **Not tested (rtl's hypothesis, carried as one):** the scattered runs take fewer traps than the ticks they span (29 of
  43, 131 of 195), perhaps because ticks wait out the non-interruptible forward scan.
- **Fold-ins:** csmint-vm, csmint-vm-nc and csmint-pmp read exactly their vectors on b42c8c644, so CSMINT holds on the
  final seal; R-80's fixed arm (b5b2-ldcexc2) reads 0x18 0x1. csmint.S's 18 physical-pool arms have no Line B form.
- **For the paper (the lead's call):** the appendix's 32 and 39 cycles per object, 129 ms, 154 ms, 0.58 s and 0.69 s are
  P1's. Its latency sentence would also need interruptibility: a 450,000-record CREVOKE restarts about 130 times under
  the tick and leaves the same result.

## Where Line B's Full-over-Plain cost sits: the Capstone builds, on one core, kernel and firmware (b5b2-attrib, board 3, 2026-11-30/12-01)

Kit b5b2-attrib-2026-11-30 (runtime/b5b2-linux: PREREG 23ae13d4bf60, Amendment 1 99b8206cbfda, RESULTS 5b9c366781a1).
Board 3, b42c8c644 read back before and after, no flash. 25 of 25 boots READ, and every one of 59 stage readings has
output hashes EQUAL to the Plain twin replay's, with a positive control that fires.

The configurations:
- (1) Plain: the Plain campaign's rvbase boots.
- (2) A2: the Plain kernel and Plain natives on b42c8c644 with the keep-tags firmware.
- (3) A3: (2) with the final trap-route kernel.
- (4) CF: the campaign's Full.

Each cell gives the mean in seconds, then (range, N).

| stage | (1) | (2) | (3) | (4) | 2/1 core | 3/2 kernel | 4/3 Capstone build | 4/1 |
|---|---|---|---|---|---|---|---|---|
| imagick | 9.72 (0.01, 4) | 9.82 (0.01, 3) | 9.89 (0.02, 3) | 11.21 | 1.010 | 1.006 | 1.134 | 1.153 |
| perlbench (makerand) | 230.43 (0.29, 3) | 233.63 (0.61, 3) | 231.92 (1.56, 3) | 277.61 | 1.014 | 0.993 | 1.197 | 1.205 |
| lbm | 960.09 (0.23, 3) | 973.94 (0.46, 3) | 980.06 (0.24, 3) | 1,015.57 | 1.014 | 1.006 | 1.036 | 1.058 |
| nab | 628.35 (0.16, 3) | 633.74 (0.04, 3) | 634.87 (0.28, 3) | 727.43 | 1.009 | 1.002 | 1.146 | 1.158 |
| xz | 4,415.44 (0.98, 3) | 4,464.26 (1.35, 3) | 4,518.10 (2.03, 3) | 4,694.83 | 1.011 | 1.012 | 1.039 | 1.063 |
| mcf | 4,641.52 (1.40, 3) | 4,774.11 (1.30, 3) | 4,790.48 (3.79, 3) | 6,367.27 | 1.029 | 1.003 | 1.329 | 1.372 |
| **geomean, the six** | | | | | **1.0144** | **1.0039** | **1.1426** | **1.1636** |

- gcc test is a record only, under the lead's rule: 1.013 / 1.017 / 1.616 / 1.664.
- The product equals CF/Plain by construction, so it is not an independent check.
- (1) ran on board 2, the rest on board 3, except the third g1b repeats of (2) and (3), which ran on board 1 (Amendment 2
  0708e9914bfa, RESULTS e7edc8346617). They lie within 0.3 s of the board-3 ranges. The campaign measured the offset
  at about 0.06 %.
- **Does not establish** any per-tick or per-fault cost of a protected task. That sits inside (4)/(3); b5b2-tickshare
  (175509343fb8) measures it.

## Line B's 1.146 against the paper's 1.087: the paper's arms differed in timer ticks, Line B's take ticks at the same rate, at a cost not yet measured (2026-12-01)

**P1 (the paper, ebc1700a macros/results.tex:235-262, generated/spec-runtime/spec-runtime.dat):**
- P1 Plain took live 100 Hz ticks through M-mode firmware, costing it 7.4-11.0 % (250 Hz reruns; x264's 8.45 % is
  imputed as the mean of the other seven).
- P1 Full's kernel deferred ticks while a Sublet program ran: 0.455 % from a probe.
- The paper's 1.087 is the ratio as measured, one run per build (results.tex:177). Its appendix estimate with ticks
  removed is **1.1815** for Full and 1.1695 for +Spatial. That estimate carries a transfer error of at least ±0.5 pp
  (P1 train PREREG Addendum 162), and Addendum 189's 2.460 factor raises it by about 0.3 pp.
- Both P1 arms ran K2N (Linux 6.4.14, NO_HZ_IDLE, HZ=100).

**Line B:**
- Both kernels are NO_HZ_IDLE at HZ=100, so both arms take ticks while busy.
- Full's tick count is measured only on the qualification kernel trapk/fpga-v1: 664,521 ticks in 6,647.43 s of mcf
  (b5b2-ticklog b341d69fcca6). That kernel is HZ_PERIODIC with TRAP_TEST on, and its firmware has no FW_FAST_RDTIME.
  The run was 4.4 % longer than the campaign's Full mcf.
- Plain's tick exposure is configuration only.
- Neither arm's tick cost is measured on Line B. b5b2-tickshare (175509343fb8) measures it.

**On the six stages both lines share** (imagick, lbm, nab, xz, mcf, x264), Full/Plain reads:

| footing | geomean | without x264 |
|---|---|---|
| P1 as measured | 1.050 | |
| P1 with ticks removed (the paper's estimate) | **1.135** | 1.162 |
| Line B as measured | **1.137** | 1.156 |

- **The geomeans agree, the stages do not.** Line B over P1's tick-free estimate reads: imagick 0.990, lbm 0.996,
  nab 1.023, **xz 0.932**, mcf 1.036, x264 1.037. With a 4.0 % spread across stages, the geomean match is precise
  only to about ±3 %.
- **Differences beyond ticks exist in both directions.** On xz and imagick, Line B's Full is faster than P1's
  tick-free Full: 4,694.83 against 4,934.13 s, and 11.21 against 11.35 s. Tick exposure only adds time, so it cannot
  produce those rows.
- **The mcf program time does not settle it.**
  - In the tick-log window, the cycles outside the kernel's stamps were 149.14 G = 5,966 s. That excludes kernel time
    on page faults and syscalls, and includes the M-mode timer path and tick refill, on the qualification
    configuration.
  - P1 Full's 5,918 s (5,945.18 s less its 0.455 % share) includes P1's page-fault and syscall time.
  - These are different quantities, so the two programs' times agree only to within several percent either way.
- **The x264 row** compares different bit-writer work on both lines (the WORD_SIZE defect, above).

**Correction to an earlier line of this doc.** "Line B's Full is slower than P1's Full" is true of time. Part of it is
tick exposure that P1 Full avoided. Not all of it: xz and imagick are faster on Line B than on P1's tick-free Full.
The rest is not attributed.

## Code placement band on Line B: relinking alone moves perlbench 4.1 % and nab 0.3 % (b42c8c644, board 2, 2026-11-27)

N = 1 per arm. Compiler lane, tests/stage2-placement-b42 RESULTS (dev 8a229f971b0b). The LSHOFFL image's own objects were relinked five ways with no object recompiled: two object-order shuffles (PL1, PL2) and three pad shifts (PL3-PL5). Each relink's twin instruction count equals LSHOFFL's within ±0.001 % per stage (PL1 passes the rule only on nab, and PL2 only on nab and perlbench; an arm is not read on a stage it fails. PL2 resizes 894 of perlbench's functions through linker relaxation, so its perlbench reading may carry code effects as well as placement.). Placement alone moves: **perlbench 11.38 s (4.08 % of 279.16 s)**, boot-to-boot 1.58 s; over the pure pad arms only, 3.47 s (1.24 %). **nab 2.21 s (0.30 %)**, boot-to-boot 0.45 s. **imagick 0.05 s (0.44 %)**, one 0.01 s tick. **gcc test 0.00 s.** **Not measured: lbm, mcf, xz, x264** (not relinked): there the size is unknown, not zero. LSRH's board failure (perlbench +3.55 s, nab +2.24 s) and the ZCB pair's (+1.15 s, +1.00 s) lie within this band. Use (the lead, 2026-12-01): every Line B row whose arms differ in code layout carries this band beside it as an uncertainty where it was measured; one placement policy for all arms is prepared (compiler/stage2-trap-spec d285d0c4b085) and applies at the next full re-run, not to campaign images. Mechanism not established: the I$ (32 KiB, 8-way, 16 B lines) and the PC-indexed branch predictors are candidates.

**The candidate placement policy fails its test (2026-12-02, board 1, b42c8c644; compiler/stage2-trap-spec, tests/placement-policy/RESULTS-step2.md, lane f0ba1a7ab557).** The candidate was chosen after step 1 (the I$ model, which could not see the band) in place of that PREREG's proposal: 256 B section alignment and --no-relax, aimed at the untagged BHT (256 B period) and BTB (64 B). Eight boots ran with no reflash, all READ, and every output equalled LSHOFFL's. The rule was a policied spread of at most half the unpoliced band, on both stages:
- **nab: 1.58 s, FAIL** (rule ≤ 1.10 s; boot-to-boot 0.16 s).
- **perlbench: 3.81 s, passes** (rule ≤ 5.69 s; boot-to-boot 0.39 s).

So this policy does not enter the re-run, and the band above stays the reported uncertainty. No tested policy passes.
- **The policy did shrink the object-order shuffles' spread** (perlbench 9.37 → 1.48 s, nab 2.14 → 0.61 s; cross-session, like the next line). This session cannot split that between the alignment and --no-relax.
- **It did not shrink the pad shifts' spread** (perlbench 3.47 → 3.81 s, nab 0.49 → 1.54 s). Those are cross-session readings. Under the policy each pad moves every instruction by a multiple of 256 B, so nab's sensitivity lies above 256 B (I$ way, D$/rodata or TLB). It is not attributed further.
- **Cost, no band:** time (mean policied against mean unpoliced) perlbench −1.92 %, nab +0.37 %; instructions +0.32 to +0.92 %. Both timed changes lie inside the band, so neither is attributed to the policy.
- **Not tested:** a 4 KiB (I$ way) policy.

## gcc on train01, the paper's gcc footing: Full/Plain 1.393, +Spatial/Plain 1.363 on Line B (board 3, 2026-12-01; N = 3 per arm)

Kit b5b2-gcctrain-2026-12-01 (runtime/b5b2-linux: PREREG 903690978afb, Amendments 1-2 8a399a760631 and af3e7d8d2575,
RESULTS 1284d93e7bd1). Session gtr-b3-20261201T0344: 9 of 9 boots READ, with each flash read back. Every .s equals
SPEC's train01 reference (c786c07f51d56232).

| arm | mean run, s (range) | over Plain | paper P1, as measured | paper P1, ticks removed |
|---|---|---|---|---|
| Plain (rvbase) | 1,382.87 (0.23) | 1 | 1 (1,474.53 s) | |
| +Spatial (14f2ef81a) | 1,884.17 (1.20) | **1.3625** | 1.1885 | |
| Full (b42c8c644) | 1,926.82 (2.28) | **1.3934** | 1.2015 | 1.3146 |

- **Full over +Spatial is 1.0226** (P1: 1.0109). The PREREG's G3 (±2 %) MISSES, and the miss is resolved: each arm's
  spread is under 0.12 %.
- **The paper's footing over eight stages.** gcc on train01 with the seven test-input stages of the Line B vs Plain
  entry (perlbench makerand only, the full test pending) gives a geomean of about **1.174 for Full** and **1.163 for
  +Spatial**. The paper reads 1.087 and 1.075 as measured, and 1.1815 and 1.1695 with ticks removed.
- **Not attributed:** why gcc's ratio is above P1's tick-free estimate. The tick shares on Line B are unmeasured
  (b5b2-tickshare).

## Embedded suites on Line B: the temporal machinery costs +0.89 % on BEEBS, +6.44 % through malloc, nothing on code without lifetimes (board 1, 2026-12-01)

Kit b5b2-suites-2026-11-30 (runtime/b5b2-linux: PREREG 109370cec879, Amendment 1 7b1501f8a201, Amendment 2
98c219197f3b, RESULTS 34127f59a53f). The same 103 B5TL1 images (K0) run on Full (b42c8c644) and +Spatial
(14f2ef81a). The session was su-b1-20261201T0817: CF, CS, CS, CF on board 1, flashes read back, 4 of 4 boots READ.
The counter gate ctrgate2 passed on every boot (highest excess rate 0.0199, bound 0.025). 101 of 101 programs read.

| subset | Full / +Spatial − 1 (geomean) | 95 % interval |
|---|---|---|
| BEEBS (93) | +0.89 % | [+0.77, +0.99] |
| upstream (80) | +0.02 % | [−0.07, +0.13] |
| through malloc (13) | +6.44 % | [+5.72, +6.65] |
| RV8 (7) | +0.03 % | [−0.05, +0.12] |
| CoreMark-derived (1) | −0.00 % | [−0.07, +0.07] |

- **Where the through-malloc cost sits.** It is the list and tree programs: sglib-hashtable +19.8 %, listsort +17.6 %,
  listinsertsort +16.3 %, dllist +15.0 %, rbtree +7.9 %. The ctl-*-libc programs cost +3.7 to +4.0 %, and the other
  five −0.7 to +0.2 %.
- **Comparison with P1.** P1 read +4.65 % [+4.40, +4.90] through malloc, with software arms on one core, so it is a
  reference only.
- **Not here:** any number against Plain (not an arm of this kit), and the mechanism of the list and tree costs.

## Line B's timer-tick shares, measured on both arms: Plain 3.2-4.2 %, Full 4.3-5.7 %; ticks removed, Line B matches P1 (2026-12-01/02)

Kit b5b2-tickshare-2026-12-01 (runtime/b5b2-linux: PREREG 175509343fb8, correction ac81c65724e9, Amendment 1
6697c25ed10c, RESULTS 452e907f104e).
- **Method.** The campaign images with only the kernel's HZ changed, 100 -> 250: Plain on board 2 (rvbase), Full on
  board 1 (b42c8c644). 6 of 6 boots READ, every stage PASS. The share is s = (r - 1)/(2.5 r - 1), the paper's formula.
  perlbench is makerand.

| stage | s_PLM | s_CF | Full/Plain as measured | Full/Plain, ticks removed | P1, ticks removed (the paper's estimate) |
|---|---|---|---|---|---|
| perlbench | 3.20 % | 4.69 % | 1.2047 | 1.1863 | (full test; not comparable) |
| lbm | 3.61 % | 4.74 % | 1.0578 | 1.0454 | 1.0624 |
| nab | 3.41 % | 4.34 % | 1.1577 | 1.1464 | 1.1314 |
| xz | 3.45 % | 4.37 % | 1.0633 | 1.0532 | 1.1411 |
| mcf | 4.24 % | 5.70 % | 1.3718 | 1.3508 | 1.3248 |

- **Line B's arms take ticks at nearly equal cost.** Full pays 0.9-1.5 pp more than Plain. On P1, Plain paid 7.4-11.0 %
  and Full 0.455 %.
- **This settles the open item of the entry "Line B's 1.146 against the paper's 1.087".** With ticks removed on both
  lines, the four shared stages read 1.143 on Line B and 1.161 on P1. Per stage they range from −7.7 % (xz) to +2.0 %
  (mcf).
- **Line B's Plain pays about half of P1's Plain share.** That accounts for much of Line B Plain's ~5 % speed-up over
  P1's. Which of the firmware, kernel and natives makes the tick cheaper is not attributed.
- **Ceiling for Sstc or a hardware time CSR:** about 3-6 % of a busy stage, per arm. The b5b2-sstc kits measure the
  M-mode path's part.

## CREVOKE's one-pass release (L3, chunk 15) on silicon: 41 cycles per node contiguous and 47 scattered, 0.58x and 0.44x of Line B's final core (named experiment seal eb0eed044, 2026-12-02)

The run:
- The seal is `caplifive_…-r80-r77-crevx-sstc_eb0eed044.bit`, sha256 3e1a57b06efd52cd…07ba. It is a NAMED experiment
  seal; the registry's default b42c8c644 is unchanged.
- The kit is crevoke-sstc-exp-2026-12-01 (rtl lane; PREREG land/rtl-crevoke-levers 240fc0d787e2). The cost images are
  crevcost-bare-2026-11-28's, byte-identical, so the base column is that kit's b42c8c644 session above.
- Session cx-b3-20261201T1830, board 3, 2026-12-02. All 21 images read, and the grader reports ALL PASS. The
  functional gates read: corrupt-pointer detection, the window property, and Sstc pass on this seal, and fail at check 9
  on b42c8c644.

| run | image (sha16) | cycles | per node | time at 25 MHz | b42c8c644 per node | ratio |
|---|---|---:|---:|---:|---:|---:|
| contiguous 100,000 | cde30a06ba7ccff7 | 4,078,982 | 40.8 | 0.163 s | 70.4 | 0.579 |
| scattered 100,000 | 3c4c04f643e90165 | 4,713,950 | 47.1 | 0.189 s | 107.5 | 0.439 |
| contiguous 450,000 | 965b14471205b82b | 18,531,105 | 41.2 | 0.741 s | 71.0 | 0.580 |
| scattered 450,000 | 66b2009b89507e05 | 21,428,172 | 47.6 | 0.857 s | 108.2 | 0.440 |

- **Mechanism:** one pass, releasing in list order, in chunks of 15 records.
  - The grader's `acc` reads 2.267 record accesses per node on every run, against 4.08 on b42c8c644.
  - Record-TLB walks are 1.13 per node scattered (b42c8c644: 3.03) and 0.004 contiguous.
- **Flat in N**, as before.
- **Interruptible:** with the 100 Hz M timer, every twin leaves the same table as its uninterrupted run (the p14
  checksums pair, 4 of 4). Each costs -0.14 % to +0.24 % of its pair.
- **Against sim:** sim predicted 0.686 and 0.548, and silicon reads about 0.8x of that. The gap is not attributed.
- **For the paper (the lead's call):** these figures belong to an experiment seal, not to the campaign's seal. Whether
  L3 goes into a campaign seal is the lead's decision.

## Revocation cost on the Optimized (Dec 11) Full seal vc4k: 40.8 / 41.1 cycles per node contiguous and 47.3 / 47.5 scattered (100,000 / 450,000), equal to eb0eed044's within 0.4 % (board 1, 2026-12-14)

The run:
- Seal: capstone-ariane e4040462f (`caplifive_…-ic64b-crvc2-nstag-vc4k_e4040462f.bit`, sha256 968ff1fe…6a55b), the
  Full seal of Optimized (Dec 11).
- Its `capstone_sublet_life.sv` is eb0eed044's, so it carries L3, the one-pass CREVOKE in chunks of 15. The record path
  differs: 13 core files, with the verdict array in `load_store_unit.sv`. That is why vc4k was measured rather than
  inferred.
- The kit is crevcost-vc4k-2026-12-14. Its PREREG is on lane land/rtl-crevcost-vc4k at 6fe76e96d770, pushed before the
  boot.
- It ran 25 byte-identical images from three earlier kits:
  - crevcost-bare-2026-11-28's control, csmint x3 and cost images;
  - R-80's ldcexc2;
  - crevoke-sstc-exp's L3 functional gates.
- Session ccv-b1-20261214T0530 on board 1: vc4k was read back resident before and after the loads, and b42c8c644 was
  restored afterwards.
- `ccv-grade.py` reads ALL PASS over 25 images.
  - The control and all four fold-ins are exact.
  - Every L3 functional gate reads: sstc-board, crevx1-4 and crevwin x5.
  - Every cost image meets its E/B/P rules: list-order ids, exact checksums at 1k/100k/450k, all four timer pairs equal.

| run | image (sha16) | cycles | per node | time at 25 MHz | restarts | eb0eed044 per node | b42c8c644 per node |
|---|---|---:|---:|---:|---:|---:|---:|
| contiguous 100,000 | cde30a06ba7ccff7 | 4,076,325 | 40.8 | 163.1 ms | 0 | 40.8 | 70.4 |
| scattered 100,000 | 3c4c04f643e90165 | 4,725,957 | 47.3 | 189.0 ms | 0 | 47.1 | 107.5 |
| contiguous 450,000 | 965b14471205b82b | 18,480,192 | 41.1 | 0.739 s | 0 | 41.2 | 71.0 |
| scattered 450,000 | 66b2009b89507e05 | 21,370,083 | 47.5 | 0.855 s | 0 | 47.6 | 108.2 |

- **Per node** is cycles / (N + 1). The time is cycles / 25 MHz, the evaluation clock (\evalFpgaClockMHz).
- **Interruptible:** under the 100 Hz M timer, each run took restarts and still left the same table as its twin.
  - contiguous 100k: 16 restarts, 31 traps at the site, +0.22 % over its twin;
  - scattered 100k: 18 restarts, 35 traps, +0.10 %;
  - contiguous 450k: 73 restarts, 145 traps, +0.16 %;
  - scattered 450k: 85 restarts, 169 traps, +0.10 %.
  - Each overhead includes the handler.
- **Mechanism, as on eb0eed044:** 2.267 record accesses per node; record-TLB walks 1.128-1.133 per node scattered and
  0.004 contiguous.
- **Against P1's paper figures** (32 and 39 cycles per object; 129 and 154 ms at 100,000; 0.58 and 0.69 s at
  450,000): this is the measured cost on the current seal. Which P1 case matches which layout here, and the wording,
  are the paper's owner's call.
- **L3 is in this seal.** L3's divergences from the reference are listed in crevoke-sstc-exp-2026-12-01/README.md. Its
  campaign status is the lead's ruling.
- N = 1, one board. Full record: the kit's PREREG.md, section "Board record".

## Sstc with a hardware time CSR on Plain: 1.07-1.58 % faster, geomean −1.34 % (experiment bitstream c2733742c, board 2, 2026-12-02)

Kit b5b2-sstc-plain-2026-12-01 (runtime/b5b2-linux: PREREG f394ce194340, Amendment 1 259d699df9b4, RESULTS
0e13577e18af).
- **Bitstream.** The rtl lane's named experiment seal on rvbase 8db8f9cda, sha256 da682bcd…a157f. It adds the time CSR
  read in hardware, stimecmp, menvcfg.STCE and STIP from a registered compare.
- **Images.** The Plain campaign's payloads.
  - **(b)** runs them unchanged: OpenSBI probes Sstc and serves the kernel's set_timer with stimecmp.
  - **(c)** changes only the DTB, to riscv,isa "rv64imafdc_sstc", so the kernel writes stimecmp itself.
  - **(a)** is the Plain campaign's means on rvbase.
- **Run.** Session sstc-b2-20261201T1613: 6 of 6 boots READ and graded PASS. Every configuration check held: sstc in
  OpenSBI's extension line, and the kernel's Sstc timer line in (c) only. perlbench is makerand, N = 2; the g1b stages
  are N = 1.

| stage | (a), s | (b)/(a) − 1 | (c)/(a) − 1 |
|---|---|---|---|
| perlbench | 230.43 | −0.74 % | −1.07 % |
| lbm | 960.09 | −0.68 % | −1.44 % |
| nab | 628.35 | −0.61 % | −1.20 % |
| xz | 4,415.44 | −0.69 % | −1.40 % |
| mcf | 4,641.52 | −0.69 % | −1.58 % |
| **geomean** | | **−0.68 %** | **−1.34 %** |

- **About a third of Plain's tick share (3.2-4.2 %) is the M-mode timer path,** and this removes it.
- **Not a campaign row, and not yet a candidate.** On Full (eb0eed044) the kernel-side step (b)→(c) reads perlbench
  3.0 % SLOWER, not faster.
  - This is b5b2-sstc-full Amendment 2 (e318ac91320f), whose prediction F2 missed.
  - The rtl lane's simulation rules out a spurious S-timer interrupt from STIP's lag.
  - An interrupt-count probe is pre-registered (Amendment 3, c3c03678f061).
- **Applying Sstc to Plain alone would move Full/Plain against Full,** so the change is the lead's call, and only for
  both arms.

## Sstc with a hardware time CSR on Full: four of five stages 1.3-1.6 % faster, perlbench 2.3-3.0 % slower (experiment seal eb0eed044, boards 3 and 1, 2026-12-02)

Kit b5b2-sstc-full-2026-12-02 (runtime/b5b2-linux: PREREG 32babc3c6665, Amendments 1-8 up to 1779e95b0dc6, RESULTS
1dfd0c5728a5).
- **Seal.** The rtl lane's named experiment seal. It carries the time CSR and Sstc, and also the one-pass CREVOKE, so
  only the DTB step (b)→(c) isolates Sstc.
- **Configurations.** (b) runs the campaign's CF payloads unchanged, so OpenSBI programs stimecmp. (c) changes only
  the DTB (isa "_sstc"), so the kernel writes stimecmp itself.
- **Run.** 13 boots over four sessions, all READ and PASS, with every configuration check held.

| stage | (b)/(a) − 1 | (c)/(a) − 1 | (c)/(b) − 1 |
|---|---|---|---|
| perlbench (N = 2) | −0.78 % | +2.20 % | **+3.00 %** |
| lbm | −1.04 % | −2.36 % | −1.34 % |
| nab | −0.86 % | −2.20 % | −1.35 % |
| xz | −0.99 % | −2.36 % | −1.38 % |
| mcf | −1.10 % | −2.64 % | −1.55 % |
| **geomean** | **−0.96 %** | **−1.49 %** | **−0.54 %** |

(a) is the b5b2-campaign CF means on b42c8c644. (b)/(a) mixes the time CSR, OpenSBI's stimecmp and the one-pass
CREVOKE.

**perlbench's slowdown repeats in every pair** (+2.27 to +3.00 % over five pairs on two boards). It follows the timer
path, not the DTB: an equal-length DTB keeping the SBI path times like (b).

**Ruled out:**
- interrupt count (timer 99.58/s in both);
- a spurious interrupt from STIP's lag (the rtl lane's simulation, 0 of 14 arms);
- a clock artefact;
- the TWC as the main carrier (+1.37 % tag-phase cycles);
- CREVOKE restarts (they resume at the next chunk, bounded near 750 cycles).

**Inside perl itself, the extra misses are L1I demand misses** (HPM passes C and D, Amendments 7-8, 1dfd0c5728a5).
Window: the 121 s of heartbeat snapshots that lie wholly inside perl, four boots per configuration on board 2. The
(b) and (c) ranges do not overlap:
- L1I misses per 1,000 instructions: 5.85-6.69 in (b), 9.15-10.61 in (c), +54 %;
- ITLB misses: +12 %;
- mispredicts: equal;
- IPC: 0.4605-0.4618 against 0.4454-0.4491, −3.0 %;
- fetch-empty cycles: +82 per 1,000 instructions, which covers the whole IPC loss.

**What causes them is open.**
- Not a core mechanism: the rtl lane's simulation of both re-arm paths gives about 1 miss per tick against silicon's
  ~380 (sstci 4a07156ae).
- Not the kernel's tick path itself: over the 113 s shell loop before perl, (c) takes fewer L1I misses than (b).
- Two branches remain: the tick evicts perl's near-capacity working set differently, or perl executes differently under
  (c).

**Status.** An experiment, not a campaign row. Adopting Sstc is the lead's call, for both arms, together with the
one-pass CREVOKE on the same seal. With b5b2-sstc-plain (−1.34 %), Sstc does not move Full/Plain against Full on these
five stages.

## x264 with the WORD_SIZE patch (x264w): Full 32,792.56 s and +Spatial 32,675.18 s at N = 3, Plain's valid stream on every boot; these supersede the x264b rows (boards 1-3, 2026-12-01/03)

tests/rtl-smoke/b5b2-x264w-2026-12-01 (dev 38fbe5f5424a; PREREG 2637df8901b4 and Amendment 1 b899647900d2 on
compiler/stage2-trap-spec, pushed before any reading). This follows the lead's decision to patch the port (the x264
retraction above).
- **The images:** the campaign's x264b images with only x264's native replaced by B5TL1's own build with
  `WORD_SIZE = sizeof(intptr_t)`: CF-B5TL1-x264w c38c9680ed7fdb66 on b42c8c644, CS-B5TL1-x264w dfc7be84f6ad5855 on 14f2ef81a.
- **What the patch changes:** Plain-matched rebuilt with it is byte-identical, and the patched encode costs −0.0036 %
  instructions on the twin.
- **Grading:** every boot passes the x264w grader 7/7 with Plain's stream eddbb331…. That grader is v2 with
  BuckBunny_New.264's key replaced by Plain's.

| x264 (test), run phase | runs, s (board) | mean, s | / Plain (31,371.50 s) |
|---|---|---:|---:|
| Full, b42c8c644 | 32,790.69 (3), 32,782.93 (2), 32,804.05 (1) | 32,792.56 | 1.045 |
| +Spatial, 14f2ef81a | 32,658.41 (3), 32,676.90 (1), 32,690.24 (3) | 32,675.18 | 1.042 |

- **+Spatial is 117.37 s (−0.358 %) faster than Full, and every +Spatial run is below every Full run.** The same-board
  pairs read −0.355 % (board 3) and −0.388 % (board 1). x264b read the same sign (−0.282 %). The cause is not
  attributed.
- **The drift control** (ldecod's gen, an unchanged binary) holds on all six boots; its seal means differ by 0.73 s.
- **Against x264b,** every run is within 0.21 % of its seal's reading.
- **The first-readings table above** still carries x264b's 1.046 and 1.043. With x264w in that row, the seven-stage
  geometric means move from 1.1461 to 1.1459 (Full) and from 1.1366 to 1.1364 (+Spatial). Both still round to the table's
  1.146 and 1.137.
- **Not shown:** why +Spatial is faster on x264; placement's share; anything about x264's protection. Plain's x264 is
  N = 1.

## The 4,096-id verdict array (vc4k) on silicon: mcf −3.93 %, gcc train01 −0.55 %, perl full test −0.60 % against nb-full; the +Spatial arm is unchanged by construction and cycle-exact in simulation (caplifive_…_e4040462f against nb-full 8b8bb0ae8, boards 1-3, 2026-12-09/11)

The seal:
- capstone-ariane e4040462f is nb-full (8b8bb0ae8) with its 64 × 4 verdict array replaced by 1024 × 4 (4,096 ids). The
  tags are in block RAM and are read one cycle ahead.
- `.bit` 11,443,722 B, sha256 968ff1feae02b598…a55b. WNS clk_out1 +2.637 ns, TNS 0 (nb-full +2.512). RAMB36 179
  (nb-full 163); LUT 169,461 and FF 77,642 placed.
- Record: `docs/plans/2026-12-09-vc4k-seal.md` (dev efe2b97b2499): the gates, the seal and every reading below.

**Timed A/B, Full arm** (runtime PREREG 6aae4a2e9f49 + Amendment 1 4285cdff0ed4; timer (c)). Each board ran an A/B
pair, with A = nb-full and B = vc4k, and r = B / A.

| stage | board 1 | board 2 | board 3 | geomean r | N |
|---|---:|---:|---:|---:|---:|
| mcf | 0.96099 | 0.96102 | 0.96012 | **0.96071** | 3 |
| gcc train01 | 0.99423 | 0.99446 | 0.99471 | **0.99447** | 3 |
| perl full test | 0.99400 | — | — | **0.99400** | 1 |

Seconds per arm are in the record. Every arm read PASS on its stage check.

- **Mechanism, read with HPM counters (one boot per seal):** the array removes capacity misses in the verdict cache.
  - mcf: verdict misses (ev23) fall to 0.273 of nb-full's (131.1 M removed), at 43.3 cycles per removed miss. That is
    −3.72 % of the window's cycles; the timed −3.93 % leaves about 0.2 point outside the window.
  - gcc train01: verdict misses fall to 0.241 (4.38 M removed), at 47.6 cycles per removed miss. That gives −0.467 % of
    the timed −0.553 %.
  - perl full test: there is no HPM image, so there is no mechanism reading.
- **Predictions:** the pre-registered mcf range was [0.967, 0.987], and silicon beat it. For gcc and perl the
  prediction was "no gain"; it rested on an mcf-only replay and missed.
- **The +Spatial arm needs no vc4k build.** nb-spatial (282cbfa6b) is nb-full with the lifetime unit stubbed:
  - Under `CAPSTONE_SPATIAL_ONLY` every verdict lookup is forced to hit (load_store_unit.sv:1452-1453), so the verdict
    array is dead logic and ev23 is 0 by construction.
  - Everything vc4k changes feeds only that array.
- **Measured in simulation** (Verilator, S12_MEM_DELAY 12):
  - The trees:
    - A is vc4k with 282cbfa6b merged (capstone-ariane e04db4922, branch vc4k-spatial-sim).
    - B is 282cbfa6b's RTL with the same tests (5fec728cc, branch nbsp-sim-base).
  - The comparison covers status, every CAPPRINT value, instructions retired and the final cycle count. It found
    **103 of 103 short-list tests identical, cycles included**: 3 capacity tests, 78 regression, 12 cost and 10 Capstone.
  - The 95-test sweep is identical on the 92 tests that ran, both by the same compare and by the full retirement trace
    (sweep-compare-rvfi.py: pc, instruction, rd value, memory address and data). 39 of them reach the 2M-cycle limit on
    both sides; they are identical up to it. rand and the two perf random tests have no log on either side, as in every sweep.
  - Control: the compare reports DIFF when one cycle count is moved by one.
  - So **+Spatial on vc4k = nb-spatial: its silicon readings carry over unchanged.**
- **Does not establish:**
  - The ≤ 1.30 Full/Plain per-stage figures; those are the runtime lane's computation.
  - The perl gain's mechanism.
  - vc4k's effect alone on the other five stages. Those were timed on vc4k only as part of Optimized (Dec 11) (VC4K-C:
    vc4k plus timer (c) plus the parity compiler options), which is the runtime lane's campaign (interim
    1091dcc66d8a), not an A/B against nb-full.

## Optimized (Dec 11) on silicon: every SPEC stage at or below 1.30; Full 1.126 and +Spatial 1.121 against Plain, temporal protection +0.4 %; own-allocator ports 1.353 (gcc) and 1.318 (perl) (runtime lane, 2026-12-12; interim, N = 1-3)

The configuration ("Optimized", internally VC4K-C):
- Full: vc4k e4040462f (the entry above);
- +Spatial: nb-spatial 282cbfa6b, cycle-identical to a vc4k-spatial build (the entry above);
- Plain: nb-plain 02aef4d75, stock software;
- all three: the Sstc timer (the kernel writes stimecmp; both kernels CONFIG_HZ=100);
- Capstone natives built for lp64d with the two parity options (compiler lane, lpfkit-sc).

Kit: `capstone/tests/rtl-smoke/b5b2-vkc-2026-12-10` (PREREG 7dcfe322c755 with Amendments 1-4; RESULTS with its update).
Numbers from `table/vkc-table.py`, the Dec-7 table generator with an Optimized track; on the Dec-7 sessions it reproduces
the Dec-7 table exactly. Full 2-3 runs per stage (boards 1, 3, 2), Plain 3 (x264 1), +Spatial 1.

| stage | +Spatial/Plain | Full/Plain | Full/+Spatial | Baseline (Dec-7) Full/Plain |
|---|---:|---:|---:|---:|
| perlbench full test | 1.2468 | 1.2590 | 1.0098 | 1.301 |
| gcc train01 | 1.2713 | 1.2836 | 1.0097 | 1.326 |
| mcf | 1.2707 | 1.2892 | 1.0145 | 1.343 |
| lbm | 1.0305 | 1.0305 | 1.0000 | 1.036 |
| x264 | 0.9986 | 0.9991 | 1.0005 | 1.009 |
| imagick | 1.1304 | 1.1304 | 1.0000 | 1.141 |
| nab | 1.0352 | 1.0358 | 1.0006 | 1.142 |
| xz | 1.0292 | 1.0293 | 1.0001 | 1.035 |
| **geomean** | **1.1211** | **1.1260** | **1.0044** | 1.1595 |

- **x264 at 0.999:** Full executes 0.95 % fewer user instructions than Plain in the run phase. That is a twin count
  (dev 68dc17c5bd06), and Dec-7's lp64 build shows the same. The ratio therefore hides a cost of about 0.9 % per
  instruction.
- **nab:** the drop from 1.142 is the FP ABI. Dec-7's Full natives were lp64; Plain's were lp64d.
- **Own allocators also protected** (Amendments 3-4, board 3, N = 1; build nested-workloads 5a63b7d55178, regrade
  a9673e70720a):
  - **gcc pool:** costs 1.0541 over the fix-only build (whose own cost is 0.9988). Against Plain: 1.3530 as a product,
    1.3515 directly.
  - **Perl's sv-heads:** costs 1.0467 over stock. Against Plain: 1.3177 as a product, 1.3174 directly.
  - Caveats: N = 1; perl's two stages ran in one boot, not counterbalanced; both Capstone perl stages MISS
    leaky-magic.t, while Plain passes it.
- **The paper:** these numbers go to nested-allocators-paper PR #23, through apply-paper.py from the table. The bound
  "below 30 %" holds for the eight standard builds and not for the ports.
- **Does not establish:**
  - N = 3 for +Spatial and x264 (repeats running).
  - The share of each lever. The vc4k entry above and the parg/sstc kits measured them one at a time.

## Optimized (Dec 11) final: every arm at N = 3 on three boards; Full 1.1261, +Spatial 1.1213, temporal +0.43 %, mcf's temporal cost 1.4 %; the ports at N = 3 (runtime lane, 2026-12-13)

Kit b5b2-vkc-2026-12-10 (runtime/b5b2-linux), RESULTS final 1703df9d86e9; the configuration and images are the section
above. Plain, +Spatial and Full each read three times per stage on three boards (gcc train01's Full four times).

| stage | +Spatial/Plain | Full/Plain | Full/+Spatial |
|---|---:|---:|---:|
| perlbench full test | 1.2465 | 1.2590 | 1.0100 |
| gcc train01 | 1.2714 | 1.2836 | 1.0096 |
| mcf | 1.2709 | 1.2892 | 1.0144 |
| lbm | 1.0305 | 1.0306 | 1.0000 |
| x264 | 0.9990 | 0.9991 | 1.0001 |
| imagick | 1.1308 | 1.1308 | 1.0000 |
| nab | 1.0354 | 1.0356 | 1.0002 |
| xz | 1.0290 | 1.0294 | 1.0003 |
| **geomean** | **1.1213** | **1.1261** | **1.0043** |

- Run-to-run spread per build and stage: at most 0.10 %; imagick (about 10 s per run) 0.19 %.
- Against the section above (N = 1-3): every printed percentage holds except mcf's temporal cost, 1.5 % -> 1.4 %.
- **Ports at N = 3** (b3-PT, b3-PT2 on board 3, b2-PT3 on board 2): gcc pool over fix 1.0540 (product with Full/Plain
  1.353; direct 35.15 %); perl sv-heads over stock 1.0469 (product 1.318). Every gcc stage PASS; both perl stages MISS
  leaky-magic.t (1 of 2) with FT-READ-GATE PASS, as in the section above.
- **Does not establish:** any train-input number other than gcc's train01; why x264's ratio is below 1 (see above).

## Embedded suites on Optimized: BEEBS +0.86 %, through malloc +6.68 %, nothing on code without lifetimes (vc4k against nb-spatial, boards 1 and 3, 2026-12-13)

Kit b5b2-suites-2026-11-30, Amendments 3 (dc590c6f58d2) and 4 (371ed62fea46), RESULTS 6f1fdb79f11d. Sessions
su4-b1-20261213T0508 and su5-b3-20261213T0753: four boots per board (CF on vc4k e4040462f, CS on nb-spatial 282cbfa6b,
CS, CF), su1c images (LPFA natives, timer (c)). All 8 boots READ, ctrgate2 PASS on every boot, every flash read back.

| subset | programs | CF / CS - 1, geomean | 95 % interval | board 1 / board 3 | Line B |
|---|---|---|---|---|---|
| BEEBS | 93 | **+0.86 %** | [+0.84, +0.88] | +0.87 / +0.86 | +0.89 % |
| upstream | 80 | **-0.05 %** | [-0.06, -0.04] | -0.05 / -0.06 | +0.02 % |
| through malloc | 13 | **+6.68 %** | [+6.56, +6.81] | +6.69 / +6.68 | +6.44 % |
| RV8 | 7 | **-0.18 %** | [-0.24, -0.12] | -0.17 / -0.18 | +0.03 % |
| CoreMark-derived | 1 | **-0.06 %** | [-0.08, -0.03] | -0.06 / -0.07 | -0.00 % |

- **Predictions:** every subset inside its band except **through malloc, above [+1.0, +6.6]** (+6.68 %). The verdict array
  did not lower the cost of these programs; per program they match Line B within about 0.9 point (sglib-hashtable
  +20.2 %, listsort +18.2 %, listinsertsort +17.2 %, dllist +15.1 %, rbtree +8.4 %).
- **Does not establish:** why those five programs cost 8-20 % (allocation-heavy, not measured); any number against
  Plain (not an arm of this kit).

## Table 3 on Optimized: run time only, two readings per application; PostgreSQL +7.74 %, SQLite +3.56 %, mruby +3.68 %, CPython +3.40 %, PHP +1.89 %, memcached +0.65 %, FFmpeg -0.21 % (vc4k, boards 1-3, 2026-12-14)

Kit b5b2-t3lpf-2026-12-14 (runtime/b5b2-linux): PREREG d43a7d1a7356 and Amendments 1-8, each pushed before its boot;
RESULTS 64614ef02787. The nested lane's t3lpf images (LPF SDK, fpga-final kernel, timer (c) DTB, FW_FAST_RDTIME): stock
against protected nested allocator, both Full, u1 p1 p2 u2 per boot after a discarded warm-up; CPython and PHP split
each reading over two boots. Every board line regraded by the nested lane (nested-workloads 53ea4e9e5310).

| application | reading 1 | reading 2 | mean | paper (P1) run time |
|---|---|---|---|---|
| SQLite (speedtest1) | +3.571 % (board 3) | +3.551 % (board 2) | +3.56 % | +1.6 % |
| CPython (pyperformance, 7) | +3.418 % | +3.391 % (board 1, both) | +3.40 % | +3.8 % |
| PostgreSQL (pgbench-derived) | +7.777 % | +7.696 % (board 2, both) | +7.74 % | +4.9 % |
| FFmpeg (300-frame decode) | -0.203 % | -0.217 % (board 2, both) | -0.21 % | <0.1 % |
| mruby (ao_render) | +3.624 % (board 3) | +3.741 % (board 2) | +3.68 % | +4.1 % |
| memcached (mc-crusher, 128 MiB) | +0.670 % | +0.630 % (board 2, both) | +0.65 % | +2.4 % |
| PHP (a tenth of bench.php) | +1.938 % (board 3) | +1.849 % (board 2) | +1.89 % | +2.3 % |
| Perl (SPEC perlbench full test) | the SPEC port, three runs | | +4.69 % | +5.3 % |

- 16 boots, every output equal to its twin, rc 0, no fault; every row inside its registered prediction.
- The two runs of a build differ by at most 0.442 % (PHP stock, across its two boots); a row's two readings by at most
  0.117 points.
- **Not measured:** the paper's "cycles outside the kernel" column. The Optimized images carry no tick-log kernel; the
  paper drops the column (the lead, 2026-12-15) and the nested lane prepares it on a tick-log kernel under Sstc.
- **Does not establish:** why PostgreSQL and SQLite rose and memcached fell against P1 (run time only cannot split it).

## The security corpus on vc4k: 265 of 266 cells equal their twins, identical to the b42c8c644 reading (boards 1-3, 2026-12-15)

The nested lane's PREREG nested-workloads 4d89f3e4af61 re-registered the six 2026-12-01 board boots (3abcc7bcfd6a)
unchanged except the bitstream; run by the runtime lane (kit b5b2-corpus-vc4k-2026-12-15, orch-cb.sh and its stubbed
dry run a4aaab9319a8, RESULTS f31c71194473); regraded at source by the nested lane (11a12ea263b2). The payloads keep
the corpus's own footing (fpga kernel, timer (b), wide-grant DTB).

| boot | board | cells equal / predicted |
|---|---|---|
| CB1 | 1 | 72 / 72 |
| CB2 | 2 | 26 / 26 |
| CB3 | 3 | 10 / 10 |
| CB4 | 1 | 138 / 139 |
| CB5 | 2 | 3 / 3 |
| CB6 | 3 | 16 / 16 |

- The one differing cell is the registered timing pair, SQLite malloc 11: NO-READING on both sides (board infra, twin
  inconclusive). No CAUGHT/MISSED verdict differs, and every tally equals the b42c8c644 reading line for line.
- **Does not establish:** the corpus on the run times' footing (timer (c), LPF images), which would need new twins.

## SPEC train on Optimized (Dec 11), N = 1: geomean Full 1.1132, +Spatial 1.1114, temporal +0.16 %; every stage at or below 1.30; mcf and xz c0 on reduced inputs; Plain x264 by a post-hoc reading rule (runtime lane, boards 1-3, 2026-12-15/18)

Kit b5b2-train-opt-2026-12-15 (runtime/b5b2-linux): PREREG and Amendments 1-5, each pushed before its boots; Amendment 6
(post hoc) and RESULTS 9acc68fcfd15, audited by claim-auditor before commit. Arms: Full vc4k e4040462f (board 2),
+Spatial nb-spatial 282cbfa6b (board 1), Plain nb-plain 02aef4d75 (board 3); the test campaign's images rebuilt with the
train inputs. Times are each stage's `runN:` lines summed, as on test (x264: run0 only).

| stage | Plain (s) | +Spatial (s) | Full (s) | +Spatial/Plain | Full/Plain | Full/+Spatial |
|---|---:|---:|---:|---:|---:|---:|
| perlbench | 19,688.96 | 24,366.43 | 24,104.29 | 1.2376 | 1.2243 | **0.9892** |
| mcf (reduced input) | 7,103.64 | 8,744.73 | 8,872.12 | 1.2310 | 1.2490 | 1.0146 |
| lbm | 12,806.74 | 13,165.60 | 13,164.57 | 1.0280 | 1.0279 | 0.9999 |
| x264 (Plain under Amendment 6) | 24,543.10 | 24,465.77 | 24,461.16 | 0.9968 | 0.9967 | 0.9998 |
| imagick | 28,716.29 | 29,723.26 | 29,715.73 | 1.0351 | 1.0348 | 0.9997 |
| nab | 45,040.52 | 47,569.08 | 47,571.47 | 1.0561 | 1.0562 | 1.0001 |
| xz (c0 reduced) = c0-red + c1 | 7,065.61 | 7,580.98 | 7,581.88 | 1.0729 | 1.0731 | 1.0001 |
| gcc train01 (not rerun; the final above, N = 3/3/4) | | | | 1.2714 | 1.2836 | 1.0096 |
| **geomean, 8 stages** | | | | **1.1114** | **1.1132** | **1.0016** |

- **Reduced inputs (the lead, 2026-12-16):** mcf's and xz c0's train inputs are OOM-killed in 962 MiB, so both run reduced
  inputs, labelled "reduced" wherever quoted; they are not SPEC train. xz c0-red alone: 1.0265 / 1.0270 / 1.0005.
- **Mixed geomean:** seven train rows at N = 1 (two reduced) and gcc train01 from the test campaign's final. (Corrected
  2026-12-19: this line first said six.)
- **Predictions:** every arm-to-Plain ratio within ±0.10 of its test ratio (x264 only under Amendment 6); Full/+Spatial
  in [0.99, 1.05] except perlbench, 0.9892, out of band and not attributed (outputs PASS, no fault; per-run 0.988-1.025,
  no common sign; kernel time and memory not readable from these captures).
- **Plain x264, Amendment 6 (post hoc).** Both Plain boots read NO READING under the binding grader: the kernel's
  `random: crng init done` printk split a SPEC-FILE header at the same uptime (27,203.84 s, 27,199.93 s), so the
  registered rerun could not help. The rule removes exactly that kernel line from every capture of the campaign before the
  unchanged grader. The 23 other readings are unchanged. The decoded outputs of both Plain captures then equal Full's and
  +Spatial's. The row is the registered rerun, 24,543.10 s; the first boot reads 24,547.64 s (repeat). Both binding NO
  READINGs stay on record.
- **Against test (final above):** mcf 1.289 -> 1.249 and xz 1.029 -> 1.073 (both reduced), imagick 1.131 -> 1.035; the
  others within 0.04.
- **Does not establish:** N > 1 on train, a train row's repeat spread, full mcf and xz c0 train inputs.

## Table 3's cycles column on Optimized: cycles outside the kernel, protected against stock nested allocator; PostgreSQL +9.54 %, SQLite +4.67 %, mruby +3.50 %, CPython +3.10 %, PHP +2.60 %, memcached +0.07 %, FFmpeg -0.10 %; perl on makerand only, +3.29 % (its run time disagrees across harnesses) (vc4k e4040462f, tick-log kernel under Sstc, boards 1-3, 2026-12-18/19)

**Superseded in part (2026-12-28):** the N = 2 cells, SQLite's and mruby's five-boot cells and perl's cycles cell on
the full test are in the next section. The N = 1 readings below stay on record.

The nested lane's kit (nested-workloads): PREREG add5fb15726e and the perl (makerand) PREREG 8cb7ad2d655f with its
Amendments 1 b5e34d2347b7 and 2 9663d16d4ff0, each pushed before its boots; results 2cd4af5b60b6 (seven rows) and
f0e4e283e54a (perl). Images: the t3lpf rows of the
section "Table 3 on Optimized" rebuilt on the tickc tick-log kernel (HZ = 100, 250,000-cycle records), the Sstc DTB
daf7b7ff; u1 p1 p2 u2 per boot after a discarded warm-up; PHP and CPython split over two boots and joined. Every capture
regraded at source by the nested lane (t3tick-grade.py c8244977) and read at source by the runtime lane.

| application | cycles outside the kernel | program instructions (board) | run time, tick boot | run time reported from |
|---|---:|---:|---:|---|
| PostgreSQL (pgbench-derived) | +9.538 % | +4.205 % | +7.683 % | the tick boot |
| SQLite (speedtest1) | +4.665 % | +0.708 % | +3.622 % | the tick boot |
| mruby (ao_render) | +3.498 % | +1.712 % | +3.518 % | the plain boots (gap 0.165 points) |
| CPython (pyperformance, 7) | +3.096 % | +1.713 % | +2.979 % | the plain boots (gap 0.425 points) |
| PHP (a tenth of bench.php) | +2.599 % | +0.753 % | +1.897 % | the tick boot |
| memcached (mc-crusher, 128 MiB) | +0.074 % | +0.095 % | +0.506 % | the plain boots (gap 0.144 points) |
| FFmpeg (300-frame decode) | -0.098 % | -0.064 % | -0.216 % | the tick boot |
| perl (makerand) | +3.286 % | +3.933 % | +3.263 % | the plain t3 boots, +1.922 % (gap 1.341 points); the row's own run time is the full test |

- **Instrument check (Tier 1, pre-registered):** on t3mc (board 1) and on t3pl every command reads program instructions
  within 0.05 % of its twin, no timer interrupt from U-mode (MTI 0 of every tick), median record delta 250,000 ± 4 cycles.
  The same three checks hold on every other capture (a supplement, not a registered criterion).
- **Run-time rule (pre-registered):** a row carries both columns from the tick boot when its tick-boot run-time change is
  within 0.12 points of the two plain readings' mean (section "Table 3 on Optimized"); otherwise run time stays from the
  plain boots and the gap is reported.
- **perl (makerand) is a different workload from the row's run time** (the SPEC perlbench full test, +4.69 %). makerand
  exercises the nested allocator little. The full test cannot be measured this way: one test.pl command (about 11,000 s)
  exceeds the tick log's 2^20 records (10,485 s at HZ = 100).
- **perl (makerand), three harnesses on the same two natives** (stock ba409ffa, heads 2aeb893a; makerand.out equal to
  SPEC's in every run):
  - tick boot (tickc): run time +3.263 %, cycles outside the kernel +3.286 %, program instructions +3.933 % (twin +3.944 %);
  - plain t3 boots (Amendment 2, P1; boards 1 and 2): +1.965 % and +1.879 %, mean +1.922 %. The registered predictions
    (within 0.12 points of +3.263 %, or near 0 %) both MISSED; the tick kernel's extra 1.34 points on this row are
    unexplained (the other rows' gaps are at most 0.43 points);
  - SPEC run.sh under the kcf loader kernel (P2; board 3), order swapped across two boots: +0.028 % (stock first) and
    +0.032 % (heads first). This is the registered "kernel or harness" branch: no first-command position effect.
  - The protected path does run under that harness: in the twin, heads executes +3.936 % image-region instructions over
    stock under run.sh on kcf (nested-workloads b6ce9d22820a; t3's twin +3.944 %), outputs equal to SPEC's.
  - Kernel against harness (Amendment 3, 1c0abc52f691; boards 1-3, 2026-12-19), the same natives and input:

    | makerand run time, heads against stock | kcf kernel | fpga-final kernel |
    |---|---:|---:|
    | init-t3 (u1 p1 p2 u2) | -0.020 %, +0.242 % | +1.965 %, +1.879 % |
    | SPEC run.sh, order swapped | +0.028 %, +0.032 % | +2.919 %, +2.766 % |

    By the registered definitions this is an interaction (the fpga-final run.sh cell misses the kernel prediction,
    +1.92 % within 0.5 points, by about 0.9); the kernel column carries most of it.
  - **The kernel axis is binary layout, not behaviour** (nested-workloads 6a24a61655c5): kcf and fpga-final have the same
    source apart from the pselect loader patch (four files, unreachable from makerand) and an equal .config, while
    fpga-final plus that patch builds a `.text` byte-equal to kcf's. Three builds (kcf, fpga-final, tickc) give three
    `.text` hashes and makerand readings of about 0.1 %, 1.9-2.9 % and 3.3 % (the range was first printed as 1.9-2.8 %;
    the fpga-final cells read 1.879-2.919 %). Only kcf and fpga-final share a source apart from the loader patch; tickc
    adds the tick log. The mechanism (cache, TLB placement or
    other) is not shown. Per-arm seconds: tests/t3lpf/tick/results-board.txt lines 311-315 at 6a24a61655c5.
  - **Consequence: this pair's run-time change moves by about 3 points across functionally identical kernel builds.**
    The perl row's run time (full test, +4.69 %) comes from the kcf build; this does not show which build is
    representative, and every perl run-time figure carries this caveat. Prior art: Line B's placement control moved perl
    by 11.38 s from relinking alone. The instruction count (+3.9 % on makerand) does not depend on layout.
  - The row's run-time cell (full test, +4.69 %) comes from that same SPEC run.sh harness on kcf. makerand is about 248 s
    of about 11,390 s per stage, so this bounds nothing about test.pl; the full test's own caveat (stage order not
    counterbalanced, heads second) stands.
- **Does not establish:** a perl cycles cell on the full test; why PostgreSQL's cycles rise more than its run time.

## Table 3's cycles column on Optimized at N = 2 (SQLite and mruby N = 5), and perl's cycles cell on the full test: +4.68 % cycles outside the kernel, no stage-order effect on cycles (nested lane, boards 1-3, 2026-12-24/28)

The nested lane's kit (nested-workloads):
- **Pre-registrations, each pushed before its boots.** `PREREG-board.md` Amendments 1 (248736acc715, a second tick boot
  per row) and 1b (cc337d7f95bf, three more t3sm boots). `PREREG-board-pl.md` Amendments 4 to 6e (the perl full test).
  6e is post hoc for one boot, below.
- **Results:** `tests/t3lpf/tick/results-board.txt` at f7fa6b333fb2.
- **Regrading:** every capture regraded at source by the nested lane with the pinned graders. The runtime lane armed the
  sessions and read each capture at source too.
- **Images:** as in the section above. The perl full test runs on its own tick kernel, below.

**The seven rows and perl (makerand) at N = 2.** Each cell is the mean of the two tick boots' pair changes. N = 1 ran
on boards 1-3 on 2026-12-18/19. N = 2 ran on 2026-12-26: board 3 for t3mc, t3sm, t3pg, t3ff and t3pl; boards 1 and 2
for the PHP and CPython halves.

| application | cycles outside the kernel N = 1 | N = 2 | cell | run time, run-time rule on the mean |
|---|---:|---:|---:|---|
| PostgreSQL (pgbench-derived) | +9.538 % | +9.539 % | **+9.539 %** | +7.684 %, the tick boot (gap 0.052) |
| SQLite (speedtest1) | +4.665 % | +4.108 % | **+4.376 %** (5 boots, span 0.557) | plain boots (five-boot gap 0.191) |
| mruby (ao_render) | +3.498 % | +3.454 % | **+3.477 %** (5 boots, span 0.044) | plain boots (five-boot gap 0.187) |
| CPython (pyperformance, 7) | +3.096 % | +3.059 % | **+3.078 %** | plain boots (gap 0.437) |
| PHP (a tenth of bench.php) | +2.599 % | +2.720 % | **+2.660 %** | +2.009 %, the tick boot (gap 0.116) |
| memcached (mc-crusher, 128 MiB) | +0.074 % | +0.070 % | **+0.072 %** | plain boots (gap 0.148) |
| FFmpeg (300-frame decode) | -0.098 % | -0.093 % | **-0.096 %** | -0.220 %, the tick boot (gap 0.010) |
| perl (makerand) | +3.286 % | +3.368 % | **+3.327 %** | (the row's run time is the full test) |

- **Reproduced within 0.25 points (pre-registered).** Seven of eight rows reproduce, in both cycles and run time.
  Program instructions repeat within 0.02 points in every row.
- **SQLite did not reproduce** (-0.557 points in cycles, -0.402 in run time). This is a failed prediction of
  Amendment 1.
  - Amendment 1b's three more boots on board 3 read +4.531, +4.303 and +4.273 %.
  - Board 3's four boots span 0.423 points (band 0.25 to 0.5, reported as such). Board 1's single boot, +4.665 %, is
    0.134 above board 3's highest.
  - One board 1 boot cannot tell a board difference from an outlier boot.
  - The cell is the mean of all five READ boots.
- **PostgreSQL's gap between cycles and run time reproduces.** Cycles +9.539 % against run time +7.684 %, a gap of
  1.854 points, equal to N = 1's within 0.001. Why its cycles rise more than its run time is still not shown. A further
  repeat cannot show it.
- **Twin cells.** memcached and FFmpeg stay below the T1 key's ~0.15 % and are indistinguishable from zero.
- **The N = 1 readings and their run-time verdicts stay on record** in the section above. SQLite's verdict moved from the
  tick boot (N = 1) to the plain boots (N = 2 and N = 5).

**perl on the full test: the cycles cell.** The makerand cell above is one ~248 s command. The row's run time is the
SPEC full test, about 11,400 s per stage. The full test needs a 2^22-record tick log, so the tick kernel is
**tickc22p**: tickc with TICKLOG_CAP 2^22 and the pselect loader patch that the full test's read gate needs. It is a
fourth binary layout beside kcf, fpga-final and tickc.
- **Images.** TK-SC-LPF-ft22 runs the stock stage first. TK-SC-LPF-ft22B is the same image with the heads stage first.
  Both are on e4040462f with the Sstc DTB daf7b7ff.
- **The tick log is read on its own console dump,** about 40.7 M characters per boot.
- **Twelve READ boots, two per stage order on each board:**
  - board 3: stock-first, stock-first, heads-first, heads-first (AABB in time);
  - boards 1 and 2: stock-first, heads-first, heads-first, stock-first (ABBA).
- **Stage order (6b and 6d).** Delta_t is the stock-first mean minus the heads-first mean, per board, pooled over the
  three boards.

| quantity, whole stage | stock-first, 6 boots | heads-first, 6 boots | pooled Delta_t | 6d verdict | cell |
|---|---:|---:|---:|---|---:|
| cycles outside the kernel | +4.679 % (span 0.166) | +4.738 % (span 0.229) | -0.060 | no position effect (\|Delta_t\| <= 0.15) | **+4.679 %** |
| run time | +4.621 % (span 0.177) | +4.826 % (span 0.237) | -0.205 | heads second reads low, within boot-to-boot variation | **+4.723 %** (order-free) |

- **Per-board Delta_t** (cycles / run time): -0.089 / -0.222, -0.036 / -0.193 and -0.054 / -0.200, all of one sign.
  The largest difference between two boots of one board and order is 0.181 / 0.206.
- **The run-time verdict** lies 0.055 beyond the 0.15 threshold, less than that largest difference. So per 6d it is within
  boot-to-boot variation. The run-time cell is the order-free estimate, with -0.102 as position's share.
- **The cycles cell** is the mean of the six stock-first boots, by 6d's rule. The order-free estimate is +4.709 %.
- **On kcf, without the tick log,** Amendment 4 measured the same question with SPEC's own run.sh, two boots per order
  (CF-SC-LPF-kffA/-kffB, boards 1 and 2):
  - Delta = -0.064 on stage run time, so no position effect at 0.15. The row's run-time cell +4.69 % stands on kcf.
  - Its four boots spanned 0.196 points, so a position effect below ~0.15-0.2 points is not excluded there either.
- **Instructions.** makerand program instructions read +3.933 % in every boot with equal /init tick passes per window.
  test.pl reads +2.612 to +2.622 %. The three boots whose makerand windows held one more pass in the heads arm (5, 5a
  and board 2's 5b) read +3.955 %. Amendment 5's P1 band (+3.93 ± 0.02) missed by 0.005 on the first boot for this
  reason. Later bands condition on the pass count.
- **Two boots were NO READING by the session's registered rule, and both stay on record.**
  - **Board 3's first heads-first boot.** The console lost 76 characters of the tick dump (CRC fail). Amendment 6c
    registered one rerun for such a loss, and the rerun was READ. That is one loss in the 13 tick dumps of ~41 M characters
    read in this campaign.
  - **Board 1's second heads-first boot.** The kernel's one-per-boot `random: crng init done` printk split a SPEC-FILE
    header, so the heads stage's read gate failed. The printk lands in the file dump between the stages in every boot
    (11,693-11,708 s on ft22, 12,227-12,246 s on ft22B). It split a line in 5 of the 13 captures: three base64 lines,
    which the grader rejoins; one dmesg replay line, which nothing reads; and this header, the only split that cost a
    reading. Amendment 6e, post hoc for this boot, takes the train campaign's rule
    (`strip-crng.py`, runtime/b5b2-linux 9acc68fcfd15, byte-identical copy). It removes exactly that kernel line before
    the unchanged graders.
  - 6e's control: on the other READ captures the readings are equal raw and stripped, and board 3's console loss stays
    NO READING. Without the post-hoc boot, the pooled Delta_t reads -0.090 / -0.239, with the same verdicts.
- **Against the row's run time.** The full-test run-time change is +4.62 % (stock-first) and +4.83 % (heads-first) on
  tickc22p, against +4.69 % on kcf. Every perl run-time figure carries the layout caveat in the section above.
- **Does not establish:**
  - N > 2 per order per board. Board 3's order in time is AABB, so drift does not cancel there.
  - Which kernel layout is representative.
  - Why PostgreSQL's cycles rise more than its run time.
  - Whether SQLite's board 1 reading is a board difference or an outlier.

## SPEC train on Optimized (Dec 11), N = 3: geomean Full 1.1131, +Spatial 1.1113, temporal +0.16 %; every stage at or below 1.30; every N = 1 ratio repeats within 0.0011 (runtime lane, boards 1-3, 2026-12-19/23)

Kit b5b2-train-opt-2026-12-15 (runtime/b5b2-linux): Amendment 7 (ee416b8d3616, the lead's "continue" of 2026-12-19,
pushed before any r2 or r3 boot) added two runs per arm and stage on the N = 1 boards, images and orchestrators; addenda
1 (ecc360a1da60) and 2 (58ddbc0f484c) registered two make-up sessions before their boots. RESULTS 1d989726d8d5. Each arm
and stage is the mean of three runs (the N = 1 run, r2, r3); ratios are ratios of means; every capture is read after
`strip-crng.py` (Amendment 6's rule, declared before these boots).

| stage | Plain (s) | +Spatial (s) | Full (s) | spread P / S / F | +Spatial/Plain | Full/Plain | Full/+Spatial |
|---|---:|---:|---:|---|---:|---:|---:|
| perlbench | 19,687.31 | 24,357.12 | 24,096.34 | 0.082 / 0.058 / 0.072 % | 1.2372 | 1.2240 | **0.9893** |
| mcf (reduced input) | 7,107.95 | 8,745.76 | 8,870.22 | 0.133 / 0.034 / 0.042 % | 1.2304 | 1.2479 | 1.0142 |
| lbm | 12,807.11 | 13,166.69 | 13,163.92 | 0.010 / 0.015 / 0.018 % | 1.0281 | 1.0279 | 0.9998 |
| x264 | 24,542.57 | 24,459.52 | 24,461.86 | 0.028 / 0.070 / 0.062 % | 0.9966 | 0.9967 | 1.0001 |
| imagick | 28,717.57 | 29,723.02 | 29,714.80 | 0.007 / 0.002 / 0.012 % | 1.0350 | 1.0347 | 0.9997 |
| nab | 45,037.90 | 47,570.32 | 47,569.92 | 0.016 / 0.016 / 0.015 % | 1.0562 | 1.0562 | 1.0000 |
| xz (c0 reduced) = c0-red + c1 | 7,064.31 | 7,581.68 | 7,581.85 | see RESULTS | 1.0732 | 1.0733 | 1.0000 |
| gcc train01 (not rerun; the test final, N = 3/3/4) | | | | | 1.2714 | 1.2836 | 1.0096 |
| **geomean, 8 stages** | | | | | **1.1113** | **1.1131** | **1.0016** |

- **Every output PASS**, 48 of 48 captures after the strip (47 under the binding grader; +Spatial x264 r2 reads NO
  READING under it and 24,448.64 s after the strip, the value Amendment 7's rule declares). No fault line in any capture.
- **Predictions held:** every stage's three runs within 0.3 % (widest Plain mcf reduced, 0.133 %); every arm-to-Plain
  ratio within ±0.01 of its N = 1 value (largest move mcf reduced Full/Plain, 1.2490 -> 1.2479); both geomeans within
  0.0001 of N = 1.
- **perlbench Full/+Spatial stays below the [0.99, 1.05] band** at 0.9893 (N = 1: 0.9892), with each arm's runs within
  0.08 %: a stable reading on these images, not attributed (perl's run time moves with binary layout, see the Table 3
  cycles section above).
- **Two VOIDs on board 1, both made up:** reduced xz c0 r2 and imagick r3 each lost a run to a start that failed twice at
  the GDB attach (no banner, no program ran); the make-ups read 3,092.41 s and 29,722.68 s. Board 1 had seven failed
  starts in all (ISSUES I-19, not attributed); boards 2 and 3 none.
- **Mixed geomean, as at N = 1:** seven train rows at N = 3 (two reduced) and gcc train01 from the test final. Each arm
  ran on one board, so arm and board are not separated.
- **Does not establish:** a cause for perlbench's Full/+Spatial; full mcf and xz c0 train inputs; kernel time and memory
  per row.
