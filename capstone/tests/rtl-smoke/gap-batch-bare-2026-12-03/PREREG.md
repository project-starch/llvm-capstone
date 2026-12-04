# The gap batch on silicon: pre-registered 2026-12-03, before either seal and before any board run

**The bitstreams.** Each is graded against its full-build keys in llvm-capstone capstone/docs/plans/2026-12-03-gap-batch.md before any flash, and cited by its seal sha256. The resident name is read back after the power cycle.
- Full: the full build of capstone-ariane gap-batch 8cce17865 (gbf).
- +Spatial: the full build of gap-batch-spatial 56a2b305f (gbs).

**Each vector** is the recorder's words at `board_rec`: SR, then the values at board_rec + 8·(1..SR), as the UART prints them. How they were taken:
- by simulating THESE images (`out/*.elf`, each objcopied to its `images/*.bin`, byte-checked; SHA256SUMS verifies);
- through the Anvil prologue, with `S12_MEM_DELAY=12` and `+time_out=3000000`, rtl_dirty=no on every tree, all three run 2026-12-03T11:07:55Z;
- Full column: comb-wt at gap-kit fd8b41648 (core = 8cce17865's). +Spatial column: s2fix-wt at 56a2b305f. Control column: gap-wt at b42c8c644, the Full batch's base, with no F1-A, F2 or auipcgp.
- rc=2 is the image's CAP_PASS spin running to the cycle limit after the report.

The vectors are in `expected-vectors-8cce17865.json`, `expected-vectors-56a2b305f.json` and `expected-vectors-b42c8c644.json`.

| # | image | sha16 | rec | SR | Full 8cce17865 and +Spatial 56a2b305f | base b42c8c644 (control) |
|---|---|---|---|---|---|---|
| 1 | sublet-life | ecbfe9171c0dbbbf | 0x80003200 | 35 | Full: b5b2-ldcfix's b42c8c644 column; +Spatial: its 14f2ef81a column (both EQUAL by script) | the b42c8c644 column (= Full's) |
| 2 | b5b2-f1hazard | 52d762b8ed5ebc2a | 0x80005000 | 15 | 0x80004000 0x1111 0x55 0x80004000 0x80004008 0x2222 0x3333 0x80004000 0x4444 0x3333 0x80004008 0x4444 0x77 0x108 0x0 | the same |
| 3 | b5b2-f2ldc | 79ca213659b07f29 | 0x80005000 | 9 | 0xa0 0xa1 0x80004120 0x0 0xa3 0x80004148 0x479 0x0 0x0 | the same |
| 4 | b5b2-auipcgp-smoke | 4bbd893fa6afc023 | 0x80005000 | 6 | 0x800042b8 0x0 0x80004000 0x2b8 0x0 0x0 | 0x0 0x0 0x80004000 0xffffffff7fffc000 0xfffffffffffffbb4 0x2 |

Every position is class E (exact). buf (0x80004000) and its zeros are in the image, so position 4.2 does not depend on DRAM contents. The exception is sublet-life's pool slots 5-9 (positions 25-34), class U as in the sibling kits.

**Reading the vectors.**
- f1hazard and f2ldc read the same on all three trees: F1-A and F2 change cycles only, never a value. That is their claim, and the vector checks it on silicon.
- auipcgp-smoke on a batch seal: S1 = pc + (4 << 12) for S1 at 0x800002b8, which is 0x800042b8. That is the definition's value: the test applies %pcrel_hi without its %pcrel_lo, so the cursor lands pc[11:0] = 0x2b8 above buf.
  - Position 2 is the load through that cursor: zeroed image memory.
  - Position 3 is the scc twin, at buf.
  - Position 4 is S1 - S3 = 0x2b8.
  - Position 5 is S4's sign extension, 0.
  - Position 6 is the trap count, 0.
- On the base, both auipcgp encodings are illegal. The handler skips them, so position 1 reads 0, positions 4 and 5 read the unadded values, and the trap count is 2.
- My first written prediction for this image (buf, 0x5a5a, buf, 0, 0, 0) repeated the test header's, which omits the %pcrel_lo. The column above is the simulation of these images, checked against the decode of the ELF (auipcgp at 0x800002b8, imm20 4).

**The session.** One board with the seal resident. The four images run in the table's order, the control first. The runner power-cycles before each image. None is expected to wedge.

**Grading on a batch seal** (use the column of the seal that is resident):
1. **VOID boot:** sublet-life's E positions are not exact for that seal's column, or any RUN line's image sha16 or rec differs from SHA256SUMS / `.rec`. A sublet-life vector equal to the OTHER batch seal's column means the wrong bitstream is resident, which is also VOID.
2. **AS PREDICTED:** each of images 2-4 reads its column exactly.
3. **FAIL F1-A on silicon:** f1hazard differs in any position.
4. **FAIL F2 on silicon:** f2ldc differs in any position.
5. **FAIL auipcgp:** the base column, which means the decode is absent and the resident bitstream is not the batch. Grade that as VOID if the readback names a batch seal and as FAIL otherwise. Any other value is also FAIL.
6. **NO REPORT** from an image is a wedge: FAIL for that image, not VOID. Everything after it in the boot is unread.

**What silicon cannot show.** Cycle counts are not part of the vector. F1-A's and F2's costs were measured in simulation (b5b2-optab; the plan's readings), and silicon timing is the runtime lane's. The LINEAR/SEALED arms (f1hazard A7-A10, auipcgp S5) stay simulation-only. They need the debug CAPTYPE, which this silicon refuses.

## Amendment 1 (2026-12-03, after the VOID gbS boot; written before any re-run): the +Spatial control's class U

**What happened.** gbS (board 2, 56a2b305f resident by readback, 16:56:38Z) graded VOID on the control. sublet-life's
causes (positions 1-14) and trap count (35) were exact on the +Spatial column, and images 2-4 matched it. The 20 pool
quadwords (positions 15-34) read 0xffffffffffffffff and 0x0 alternating, against a column of 0.

**Cause: the column's defect, not the seal's.**
- On +Spatial the lifetime unit is capstone_sublet_life_stub.sv. Its memory write channel is tied off
  (`_mem_ch_write_req_valid = 1'b0`, :155), and its header states "the table is never read or written".
- So nothing in this image writes the pool on 56a2b305f. Its column's zeros are the simulator's zeroed memory, and on
  silicon those words hold DRAM residue: zeros on board 1 (all six 14f2ef81a captures), Linux leftovers on board 2
  after KG's boots.
- The pre-registration classed only slots 5-9 (positions 25-34) as U, the Full unit's unwritten slots. It carried that
  set to +Spatial without asking which slots the stub writes.

**Amended class U for sublet-life, by column** (machine-readable as `class_u_positions_1based` in each
`expected-vectors-<seal>.json`):
- b42c8c644 and 8cce17865: positions 25-34, as before. The full unit writes slots 0-4 at reset and through the test's
  operations. The board lane's twelve b42c8c644 captures of this image match every other position, including slot 2's
  zeros, seven of them after Linux boots left residue in slots 5-9.
- 56a2b305f: positions 15-34, all twenty pool quadwords. The causes 1-14 and the trap count 35 stay exact. They alone
  tell +Spatial from Full: positions 4, 7, 11 and 12 read 0x0 / 0x0 / 0x1d / 0x0 on +Spatial against 0x19 on Full, and the
  trap count 3 against 6.

**Re-run.** The runtime lane's amendment decides whether gbS runs again under this column. The other three images' rules
are unchanged. gbS's VOID boot stays on record as VOID; this amendment does not regrade it.
