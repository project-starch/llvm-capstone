# Lever 1 on silicon: does an unfreed tag write cost the core cycles at gcc's store density? Pre-registered 2026-12-03, before any board run

**The question.** Lever 1 is tag-word write coalescing in wt_axi_adapter. Before any design, the runtime lane asked how
much of gcc's tag traffic the core actually waits for. Its evidence so far:
- gcc train01 on b42c8c644 (TAGF-gtr) reads ev28 (tag-phase cycles) 8.3 % of cycles, about 9.4 cycles per tag
  operation once page fills and CPTAG walks are taken out (the rtl lane's split, from source);
- in simulation (capstone-ariane tag-expose, the READ notes in `tests/tag-expose.S`) a tag op costs one issue cycle when
  the store path is idle and its whole queueing time when the path is saturated. At gcc's density (21 instructions per
  store) the simulator is saturated: 14.9 cycles per blind tag write against 0.0 at GAP 64.

Simulation latency is not silicon latency. This kit reads the same four sections on the board, so the regime and the
exposure come from silicon. The runtime lane decides lever 1 from it together with compiler's census (lane 7218247c59d3:
60 % of tag writes have a same-word predecessor within 7 stores).

**The bitstream.** Any Line B seal with this tag path: b42c8c644, or either gap-batch seal (8cce17865 Full, 56a2b305f
+Spatial). The adapter and perf_counters.sv are byte-identical across the three (`git diff --stat` empty). The images
must be run after a cold boot of their own (each image its own JTAG load), as the board lane's bare runners do.

**The images** (build.sh; `images/SHA256SUMS`; capstone-ariane tag-expose 7f77b1432, `tests/tag-expose.S` byte-equal to
it, checked by build.sh with VP_SRC):

| # | image | sha256 (16) | board_rec | SR |
|---|---|---|---|---|
| 1 | sublet-life (control) | ecbfe9171c0dbbbf | 0x80003200 | 35 |
| 2 | tag-expose-21 (GAP 21: gcc's density) | f24509c5435f5fa0 | 0x8002d000 | 33 |
| 3 | tag-expose-64 (GAP 64: past the simulator's store drain) | bf45bede01f35f28 | 0x8002f000 | 33 |

No image holds a custom-3 encoding. The data capability is minted through CSMINT, and capenter is not used, since it is
illegal on Line B. The sections run in integer M mode; the tag path is address-based.

**What a tag-expose vector holds.** 33 words: four sections U, B, F, M of 8, then the trap count. Each section is:
cycles, instret, ev24 (tag reads), ev26 (tag writes), ev28 (tag-phase cycles), ev6 (store instructions), ev14
(scoreboard full), ev27 (page fills).
- U: 2,048 stores to unmarked pages (no tag write: the control).
- B: 2,048 stores to marked pages never loaded (every one a blind tag write).
- F: the same after each tag word was loaded once (TWC-resident: freed).
- M: gcc's mix (43 % of words preloaded) plus one tag read per tag word.

The counters after the first are read after earlier records were written. That is why ev6 reads 2,073 (2,048 stream
stores + 25 recorder stores) and instret includes the wrapper's record code. Both are deterministic.

**The expected vectors** (`expected-vectors-b42c8c644.json`). These come from simulating THESE images through the Anvil
prologue (gap-wt `.sup/tagkit2`, rtl 7f77b1432 = b42c8c644 + tests, dirty=no, S12_MEM_DELAY 12, time_out 8,000,000; rc=2
is CAP_PASS's spin to the limit after the report):
- **sublet-life:** equal to the gap-batch kit's b42c8c644 and 8cce17865 columns, by script. The control's columns for
  all three seals are copied into `control-columns.json` from that kit (llvm-capstone land/rtl-gap-batch e6d0a397ffca,
  `expected-vectors-<seal>.json`); on +Spatial (56a2b305f) it differs from Full's in 14 positions.
- **tag-expose-21:** 0x18118 0xab1c 0x0 0x0 0x0 0x819 0x0 0x0 | 0x1f8a3 0xab1c 0x0 0x800 0x6f4f 0x819 0x0 0x0 | 0x181cc
  0xab1c 0x0 0xd 0x1a4 0x819 0x0 0x0 | 0x1f486 0xad1c 0x100 0x48c 0x2d89 0x819 0x0 0x0 | 0x0
- **tag-expose-64:** 0x413e3 0x2031c 0x0 0x0 0x0 0x819 0x0 0x0 | 0x413e6 0x2031c 0x0 0x800 0x800 0x819 0x0 0x0 | 0x41424
  0x2031c 0x0 0xd 0xd 0x819 0x0 0x0 | 0x477dc 0x2051c 0x100 0x48c 0x58c 0x819 0x0 0x0 | 0x0

**The grader** is `grade-tag-expose.py <session dir> <seal column>`. It reads `<session>/<image>/uart.txt`, the board
runners' layout, and takes every expectation from the JSON files, never from this prose. Exit 0 = AS PREDICTED,
1 = MISS, 2 = VOID or NO DATA. It prints the readings below and GAP 21's regime. `grade-selftest.py` holds its
controls on board-format captures built from the image sims. All cases read as stated before any board boot:
- the exact vectors read AS PREDICTED on b42c8c644, 8cce17865 and 56a2b305f (the last with its own control);
- the b42c8c644 control graded as 56a2b305f reads VOID;
- one perturbed class-E value, at either GAP, reads MISS, and so does a missed prediction (GAP 64 X = 2, or F 2 % off
  U);
- a class-P deviation alone reads AS PREDICTED, printed;
- each VOID rule fires: U's ev26 nonzero, an ev27, a lost SV, a console splice inside an SV token;
- missing data reads VOID.

**Correction before any tag-expose boot** (the board lane's catch, 2026-12-03, from real captures of this control image).
The first grader (baa07ae04f8e) compared all 35 control positions, although the gap-batch kit classes pool slots 5-9 as
U. Eight of the board's twelve b42c8c644 captures of this image differ from the sim column only there (seven at 1-based
27-34, one at 28, 30, 32, 34), so that grader would have voided most silicon controls. The grader now excludes them (from
the JSON). Five self-test cases were added, which is 20 in all:
- the two real difference shapes read AS PREDICTED;
- a control off at index 23 or 34, just outside the U range, or at a cause, reads VOID.
The 15 earlier cases had no silicon-shaped control: that is the gap.
A second correction, the same day, from the VOID gbS boot of the gap-batch kit (its PREREG Amendment 1): on +Spatial
(56a2b305f) the stub never writes the pool, so all twenty pool quadwords (0-based 14-33) are class U there. The class-U
list is now per column (`class_u_indices_0based_by_column`). Two more self-test cases, 22 in all:
- gbS's residue shape on the +Spatial column reads AS PREDICTED;
- the same residue on a Full column reads VOID.
Full's columns are unchanged, so the run pinned at d62e42a1cf2b grades Full identically.

**Classes, per tag-expose position.**
- **E (exact; any mismatch is FAIL-E, read before anything else):** instret ×4, ev6 ×4, ev27 ×4 (all 0), the trap count
  (0), U's ev24 and ev26 (0), B's ev26 (2,048), B's ev24 (0).
- **P (predicted from the design, a deviation reported and explained, not void):** F's ev26 13 (8 marking granules + 5
  from the tag base's byte-5 offset), F's ev24 0, M's ev24 256 and ev26 1,164. These depend on the TWC's installs, which
  silicon timing could in principle poison.
- **M (measured, the readings):** cycles ×4, ev28 ×4, ev14 ×4.

**VOID** (no reading taken from the image):
- the control does not read its column on that bitstream at a class-E position. Its pool slots 5-9 (0-based 24-33,
  the gap-batch kit's positions 25-34) are class U, as in that kit: `control-columns.json` lists them. The trap count
  (0-based 34) is exact;
- the image's sha256 or board_rec differs from the table;
- SR ≠ 33;
- U's ev26 ≠ 0, or any ev27 ≠ 0. Either means pages left marked by earlier code, i.e. not a cold boot.

**The readings** (per GAP, from silicon):
- drain = U cycles / 2,048: silicon's cycles per store with no tag cost;
- X = (B − U) / 2,048: cycles the core loses per blind tag write;
- q = ev28(B) / 2,048 − 1: the queueing above the one-cycle issue per write;
- ρ = (B − U) / (ev28(B) − ev26(B)): the share of the queueing the core waits for (simulation: 1.16 saturated, 0 idle);
- F − U, as a fraction of U (simulation ≤ 0.2 %).

**Predictions** (written before any board run):
1. E-class positions as listed, on every Line B seal.
2. GAP 64: X < 1 cycle per write. Silicon's store drain is not expected to exceed 64 instructions' time.
3. GAP 21: not predicted in value; it is the measurement. Whichever regime U shows, X and ρ are read as follows:
   - **saturated:** drain(21) ≥ 0.6 × drain(64) (U barely speeds up with a third of the instructions). Expected then:
     ρ ≥ 0.7, as in simulation.
   - **compute-bound:** drain(21) ≈ drain(64) × 21 / 64, within 25 %. Expected then: X < 1.
   - **in between:** reported as such, with X and ρ.
4. F within 1 % of U at both GAPs.

**What it decides** (the runtime lane's call; this file states only what the reading supports):
- **GAP 21 saturated with ρ ≥ 0.7.** Silicon exposes the tag queueing at gcc's density, as the simulator does. The
  inference "gcc's ~9.4 cycles per tag op are mostly exposed" gains direct support, and with the census lever 1 is
  worth a design (R-74 class: twc-reach-st and tw-fill-gap arms first).
- **GAP 21 compute-bound with X < 1.** At gcc's average spacing silicon hides tag writes. gcc's ev28 then comes from
  bursts denser than one store per 21 instructions, and how much of that the core waits for stays unmeasured: lever 1's
  case weakens to a burst-density question.
- **GAP 64 X ≥ 1.** Silicon's store path is slower than any GAP in this kit can relieve. The kit needs a sparser arm
  before it decides anything.
