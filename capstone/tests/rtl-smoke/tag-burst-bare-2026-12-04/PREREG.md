# Lever 1, the burst arms: do unfreed tag writes cost the core cycles when gcc-dense stores come in bursts? Pre-registered 2026-12-04, before any board run

**Why this kit.** tag-expose-bare-2026-12-03 read AS PREDICTED on board 1 (gap-batch Full 8cce17865), in the
compute-bound branch:
- at one store per 21 instructions (gcc's mean), silicon drains each store and its blind tag write with no queueing;
- X was -0.01 cycles per write, and ev28 = ev26.

gcc itself reads ~9.4 tag-phase cycles per tag op (TAGF-gtr; the rtl lane's split), so its queueing must come from
bursts. Compiler's census (lane 7218247c59d3) says 60 % of gcc's tag writes have a same-word predecessor within 7 stores.
The runtime lane asked for the same sections with the stores in bursts.

**The arms** (capstone-ariane tag-expose bda6723a5, tests only, on b42c8c644; `tests/tag-expose.S` byte-equal, checked by
build.sh with VP_SRC). GIN is the number of instructions per store inside a burst of 8 stores, one 128-byte block; GAP
stays the mean. Each block is 8 x (GAP - GIN) filler, then 8 x (GIN - 1 filler + sd). GIN = GAP reproduces the earlier
kit's code byte for byte: its GAP 21 and 64 images rebuild to their recorded sha256.

| # | image | GAP / GIN | sha256 (16) | board_rec | SR |
|---|---|---|---|---|---|
| 1 | sublet-life (control) | | ecbfe9171c0dbbbf | 0x80003200 | 35 |
| 2 | tag-burst-21-1 | 21 / 1 (8 back-to-back stores per burst) | abdd48471ceb33a1 | 0x8002d000 | 33 |
| 3 | tag-burst-21-5 | 21 / 5 | 4c39e31f2456fb01 | 0x8002d000 | 33 |
| 4 | tag-expose-2 | 2 (continuous: the saturated reference) | b55ec4e6d0338335 | 0x8002d000 | 33 |

- Each image needs a cold boot of its own.
- The same seals qualify as for tag-expose-bare: b42c8c644, 8cce17865, 56a2b305f. Their adapter and perf counters are
  identical.
- The vector layout, the classes (E, P, M), the VOID rules and the per-column control (`control-columns.json`, class U
  per column) are tag-expose-bare-2026-12-03's PREREG unchanged.

**Expected vectors** (`expected-vectors-b42c8c644.json`). They come from simulating these images through the Anvil
prologue (gap-wt `.sup/tagkit3`, rtl bda6723a5, dirty=no, S12_MEM_DELAY 12). The control equals the gap-batch kit's
b42c8c644 / 8cce17865 column.
- **tag-burst-21-1:** 0x181ef 0xab1c 0x0 0x0 0x0 0x819 0x0 0x0 | 0x1f979 0xab1c 0x0 0x800 0x6fcc 0x819 0x0 0x0 | 0x1826e 0xab1c 0x0 0xd 0x1a4 0x819 0x0 0x0 | 0x20ea2 0xad1c 0x100 0x48c 0x34ad 0x819 0x0 0x0 | 0x0
- **tag-burst-21-5:** 0x18221 0xab1c 0x0 0x0 0x0 0x819 0x0 0x0 | 0x1f945 0xab1c 0x0 0x800 0x6f93 0x819 0x0 0x0 | 0x182be 0xab1c 0x0 0xd 0x1a4 0x819 0x0 0x0 | 0x20a61 0xad1c 0x100 0x48c 0x34ad 0x819 0x0 0x0 | 0x0
- **tag-expose-2:** 0x17931 0x131c 0x0 0x0 0x0 0x819 0x0 0x0 | 0x1f105 0x131c 0x0 0x800 0x6fe6 0x819 0x0 0x0 | 0x179f9 0x131c 0x0 0xd 0x1a4 0x819 0x0 0x0 | 0x1eca4 0x151c 0x100 0x48c 0x43f1 0x819 0x6b6e 0x0 | 0x0

**Simulation predictions, written in the test header before the run: all held** (in-tree `.sup/tagx4`):
- every count as at GAP 21;
- X about 15 cycles per write in all three arms (15.01, 14.96, 15.02);
- the burst arms' U within 5 % of GAP 21's U (+0.15 %, +0.26 %);
- the burst arms' instret equal to GAP 21's (43,782).

**The grader** is `grade-tag-burst.py <session dir> <seal column>`, derived from grade-tag-expose.py.
- It takes every expectation from the JSON files. Exit 0 = AS PREDICTED, 1 = MISS, 2 = VOID or NO DATA.
- MISS: a class-E position off, or F more than 1 % from U in any arm. X carries no value prediction on silicon; it is the
  measurement.
- It prints drain, X, q, rho per arm. It classes each burst arm against the continuous arm's X, which is the silicon
  saturated reference: HIDDEN if X < 1, EXPOSED if X >= half the reference and the reference >= 1, PARTIAL otherwise.
- `grade-selftest.py` holds 24 cases, all as stated before any board boot:
  - the tag-expose kit's 21 exit-code cases, carried to these images, which include the real class-U control shapes;
  - three classification cases: all hidden; a reference of 15 with bursts of 10 and 3 (EXPOSED and PARTIAL); and the
    simulated vectors, which class EXPOSED.

**What it decides** (the runtime lane's rule, stated before the run):
- **The burst arms HIDDEN (X < 1).** A burst of eight unfreed tag writes does not stall the core on silicon. Lever 1
  closes for gcc.
- **The burst arms EXPOSED.** Bursts stall the core by the saturated cost, and the census's 60 % coalescable decides
  whether a design is worth its R-74 risk.
- **PARTIAL.** The fraction is the reading. The runtime lane weighs it with the census.
- **tag-expose-2's X < 1.** Silicon hides tag writes even at one store per two instructions. The burst arms then cannot
  expose them, and lever 1 closes.
