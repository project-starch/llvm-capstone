# Paper claims checked against Line B's final core (b42c8c644), and the stage-2 decoder side (2026-11-26)

*RTL lane. Asked by the runtime lane after the lead's re-read of the paper (ebc1700a). Board-free: every reading here is
the RTL source at b42c8c644 or a simulation of it. The paper itself is not touched.*

Tests live on capstone-ariane `b5b2-hangmon-c`, whose core is b42c8c644's plus SUP_TRACE-only monitors and comments.
- Pre-registered at d2efe50d8; first cuts read there.
- Second cuts pre-registered at a4305cb8d; their results recorded at 9ed07e2db.
- Runs in s2pre-wt `.sup/paper1` and `.sup/paper2`: dirty=no, memory delay 12, each model's verFiles carrying
  +R43_TRACE.

## The three claims

| Paper | Claim | On b42c8c644 | Evidence |
|---|---|---|---|
| 5.2 | "a separate record TLB of N entries supplies the record page" | **present, N = 16** | source (below) |
| 5.3 Release | "a slot that has used up its generations retires" | **holds**, at the core and against the reference | b5b2-genlim, sublet-life-diff |
| 5.3 Access | "discards pending fills that predate a record update and replays younger accesses that checked the old generation" | **holds on the instance reached**, warm and cold | b5b2-relrace-warm/-cold/-live |

### 5.2: the record TLB

- `ex_stage.sv:2218` `localparam int unsigned PwTlbN = 16`, inside `if (CVA6Cfg.CAPSTONE_EXT)` (:986), with its Sublet
  parts under `ifdef CAPSTONE_SUBLET_FMT`.
- It is fully associative. The tag is slot[30:8], one record page of 256 records. It holds the page address [55:12],
  and replacement is round-robin (`pw_tlb_rr_q`, 4 bits).
- It is looked up from flops only (:2289-2302). It is filled after a directory walk unless the namespace flushes in
  that cycle (:2394-2399), and flushed whole on every namespace flush (:2402-2405).
- Flat tables bypass it (`pw_flat`, :2385).

### 5.3 Release: retirement at generation 2^32 - 1

The rule is in `capstone_sublet_life.sv`: `GEN_LIM = 2^32 - 1` (:115-116). A release whose next generation reaches it
(:626-633) does three things:
- it writes the retired word {GEN_RET, 0};
- on a paged table it adds one to the header's retired count;
- it pushes nothing.

**Before today** the only test of the limit was sublet-life-diff's `hi-gen` case (317af40e8). That case reaches the
limit by CRENEW, the out-of-place path. Nothing released a record at 2^32 - 2 by CREVOKE.

**b5b2-genlim**, core level, has a control one generation lower. The free head holds generation G; CDERIVE pops it and
CREVOKE releases it. S reads the record and the header straight after the release, and a second CDERIVE follows.
Both arms read exactly as pre-registered:

| arm | G | id1 | record w0 / w1 after the release | q1 | retired | id2 |
|---|---|---|---|---|---|---|
| default | 2^32 - 2 | 0x7fffffff00000064 | 0x0 / 0xffffffff00000000 | 0x0 | 0x1 | 0x100 (next) |
| GL_CTL | 2^32 - 3 | 0x7ffffffe80000064 | 0x0 / 0xfffffffe00000000 | 0x100000064 | 0x0 | 0x7fffffff00000064 (reissued) |

The first cut's GL_CTL was VOID at three positions by my prediction error: M read the table after the second CDERIVE
had re-popped record 100. Its id2 already showed the push. The second cut reads before that CDERIVE.

**Unit level, sublet-life-diff.py.** New cases: `kill-hi-gen` and `paged-kill-hi-gen`, each with a `-ctl` one generation
lower.
- Built here: the reference harness from capstone-qemu da49602d76 by build-harness.sh, and tb_sublet_life with the
  host's Verilator 5.020, not the project's 5.008.
- 84 of 86 cases equal the reference. The 5 recorded divergences behave as recorded, and every answer kind is produced.
- In the two new limit cases the release itself equals the reference: record dump, retired count, no push, and the
  next CDERIVE.
- They differ in ONE answer: a liveness query for {2^32 - 1, slot} after the slot retired. The reference answers dead
  (`cap_rev_table_sublet_live_word`, cap_rev_table.c:460-463: `!sublet_retired(gen) && gen == id_gen`). The RTL's
  query answers live: `S_Q_W`, capstone_sublet_life.sv:398, `rlive_q <= !rsp_bad_q && (r_gen(rsp_w1_q) == id_gen)`,
  with no retired-generation term.
- The LSU's probe path excludes the retired word (ex_stage.sv:2628-2629), so this shape cannot allow an access.
- This is ISSUES R-84 (A), claim-audited, and row D11 of the B5b-1 format plan's divergence table. The other two shapes first filed there, a slot at or above `next` and a header that fails validation, are that table's D1 and D4, recorded and ruled on 2026-11-22. I re-derived them (corrected in R-84).
- Superseded detail, kept for the record:
  - The query reads the record alone, so it also answers live for a slot at or above `next`, and for any slot of a
    table whose header fails validation. Both are measured on scratch streams; the reference answers dead.
  - Its only sender under Sublet is LCC selector 0, which grants no authority.
  - No instruction issues an id with generation 2^32 - 1 or at or above next. Such an id needs a forged tag (S-30).
  - Whether the ACCESS path shares the last two shapes is not tested, and R-84 names the arm that would settle it.

### 5.3 Access: a release in flight against a younger access (the record path's analogue of R-74)

**The mechanism in RTL** (load_store_unit.sv):
- A pending probe resolves on any read of its node (:1833-1836), so a read made before the release can fill ALLOW.
- The release's write invalidates the ALLOW record and the cache entry (`rvc_ok_kill`, :1415-1429). An invalidation in
  the resolving cycle beats the set (`rvc_set_kill`, :1838-1841). `rvc_inv_now` denies an access in its cycle
  (:1471-1475).
- The CREVOKE's commit flushes and refetches everything younger (commit_stage.sv:951-954).

**Before today** no Line B test put a release in flight against an access that checked the old generation.
b5b2-crevint's CI_YLDC issues an LDC during a CREVOKE walk, but through a live child.

**b5b2-relrace-warm / -cold / -live** are b5b2-crevint with an independent plain load right after CREVOKE o, x31 = 0x5e
before it. The walk ends o and its 200 children.

**First cut VOID** (through x25, the CREVOKE's own rs1). The vectors read as predicted, but the window was not reached:
the load's only verdict follows o's release write.
- Every capability op but LDC, the raw ops and a non-UNINIT STC claims its rs1 while issued (`gpr_clobber_vld`,
  issue_read_operands.sv:648-656), so a younger reader of the CREVOKE's operand waits for its writeback.
- So **a younger access through the revoked register itself cannot race the release, by construction.**
- The race goes through another register holding a capability the same CREVOKE ends.

**Second cut:** the load goes through o's last child (slot 0xcf), released at cycle ~115,300 of a walk from ~101,200.

| arm | reading | window |
|---|---|---|
| warm | 0x19 ... 0x5e ... 0x2 | first verdict `hit=1 live=1 exc=0`, before the child's release write: it **checked the old generation**; re-executed after the commit flush `live=0 exc=1` (25); x31 still 0x5e, never committed |
| cold | 0x19 ... 0x5e ... 0x2 | a miss (`replay=1`) whose probe resolved `-> ALLOW` **before the release write**: a fill that predates the update; invalidated by the release; the re-execution denied (25) |
| live (control) | 0x0 ... 0x0 ... 0x1 | the same load through the root completes: the sentinel is replaced, so the detector sees a completed load |

The full vectors are in the test header. N = 1 race instance per arm, at one timing: not a proof for every timing.

## Stage 2: the decoder side (for the compiler lane's spec)

- **Zcb is decoded.** The config package sets `CVA6ConfigZcbExtEn = 1` (:77) and Zcmp 0. compressed_decoder.sv:152-153
  decodes `OpcodeC0Zcb` under `CVA6Cfg.RVZCB`. Q0 100 [12:10] = 100..111 stay free.
- **The mode bit's home (agreed with the compiler lane, its spec compiler/stage2-trap-spec cec9f6b8cea9).**
  - A separate flop `crvc_q` is loaded from bit 0 of the srevroot write (csr_regfile.sv:2076, which already flushes)
    and read back in bit 0 (:1104).
  - It is effective only in protected U: `crvc_o = crvc_q && cap_data_ctx[0]` (:3013-3014). The protected-U predicate
    and the table address are unchanged.
  - The other srevroot write, at csr_regfile.sv:2146, has no driver on Line B:
    - CSRUNV is illegal at decode under Sublet (decoder.sv:1492-1500).
    - Every switcher arm for id 67 is gated on `is_runv` (capstone_dom_switcher.anvil:556-574, :324, :510).
    - The non-CSRUNV full walk ends at id 66 (:575-576).
    - The spec still clears crvc_q there, as a defence.
- **Size and gate.**
  - The change is confined to compressed_decoder.sv (one instance, id_stage.sv:167). Each form is a fixed bit
    permutation into an existing 32-bit Capstone encoding.
  - The decoder's output feeds `id_stage_i.genblk2[0].decoder_i.instruction_o`, on the standing UNOPTFLAT list. So the
    **synthesis-only gate comes first**.
  - pc + 4 sites re-read: frontend.sv:449; commit_stage.sv:953's flush_commit list has none of the stage-2 shapes.

## Six more claims of sections 1, 5 and 6, checked against Line B (2026-11-28)

*RTL lane, item 2.8 of docs/plans/2026-11-28-line-b-completion.md. Every reading below is a source line at b42c8c644
(capstone-ariane), or in the kernel that the campaign rows booted. That kernel is `<hdd>/capstone/trapk/fpga/linux-6.1`,
the source of the 165.03 G row's payload 539b2ef41ee4d444..., whose .config equals trapk/fpga-v1's except the initramfs
path. Kernel files are cited by path and the first 16 hex digits of their sha256. The paper is the submitted ebc1700a.
It is not touched here; the wording is the lead's.*

| Paper (ebc1700a) | Claim | On Line B | Evidence |
|---|---|---|---|
| 5, Lifetime record (:47-55) | 16-byte record: generation 32 bits, the other three fields 31 each, 3 bits reserved | **holds** | capstone_sublet_life.sv :9-10, :130-147 |
| 5, Allocate (:107-113) | a batch is 16 record pages (4,096 records) by default, and T starts with one batch | **holds** (P1 started with four pages) | kernel sublet-table.c :54, :578 |
| 5, Release (:124-128) | CREVOKE ends the object and its descendants "in one pass over their records" | **does not hold as worded:** a forward scan, then a backward check and release in chunks of 64 records, interruptible | capstone_sublet_life.sv :34-51, :126 |
| 5, Release (:130-133) | it fails on a stale capability, "checked before it changes any record" | **holds** for the stale case; across chunks, see below | capstone_sublet_life.sv :478-481 against the kill path's writes |
| 6, Address Space Layouts (:44-55) | a CDERIVE below R per region (code, data, stack, each mmap); munmap checks the reference live, CREVOKEs it, and only then removes the pages | **holds**, with munmap's revoke only when the unmap removes the block's last pages | kernel sublet-table.c :504-545, :730-737, :813-826; sublet-blocks.c :35-75, :96-123, :244; mm/mmap.c :2406, :2782-2783 |
| 1 (:96-97) | "Programs that use capabilities run in a dedicated mode with user-space privileges" | **a configuration of U, not a separate mode:** protected U is U with srevroot != 0, chosen per process by the kernel | csr_regfile.sv :3012-3015 (cap_data_ctx_o[0]); capmode tied to 0 (:348-349) |

**The record layout.**
- capstone_sublet_life.sv :9-10 states the packing: word 0 = {next[29:0] at 63:34, depth[30:0] at 33:3, zero[2:0]};
  word 1 = {generation[31:0] at 63:32, previous[30:0] at 31:1, next[30] at 0}.
- The accessors at :130-147 (r_next, r_depth, r_prev, r_gen; mk_w0, mk_w1) read and write exactly that.
- So: a 32-bit generation, three 31-bit fields (previous, next, depth) and 3 zero bits, 128 in all, as the paper
  says. The reserved bits sit at word 0's low end, and next straddles the two words.

**The initial table size.**
- The kernel creates each context's table with node_initial_pages record pages (sublet-table.c :578,
  `sublet_table_grow(c->table, 1, node_initial_pages, node_initial_pages, &pages)`).
- node_initial_pages defaults to CV_TABLE_BATCH_PAGES (:54) = CAP_REV_SUBLET_BATCH_PAGES = 16 (cap_rev_table_abi.h
  :116, f952b49103024d65). A page holds 256 records (sublet-format.h :80, e37613d6d4c06a58), so one batch is 4,096
  records.
- Growth adds node_batch_pages, also 16 (sublet-table.c :54, :110).
- Both are module parameters. Neither the board's bootargs (caplifive-b5b2.dts :10: "earlycon console=ttyS0,57600
  rdinit=/init sublet.dom_binfmt=1") nor CONFIG_CMDLINE sets them, so the booted kernel uses the defaults.
- sublet-table.c is e94037ad98b917db.

**CREVOKE is not one pass on Line B** (capstone_sublet_life.sv :34-51, the interruptible CREVOKE of B5b-2 4(b)).
- A forward scan finds the run's last record t.
- The run is then released from its end backward, in chunks of at most KCHUNK = 64 records (:126). Each chunk is
  checked walking back from t (live, deeper than the operand, a prev that names it as next) before any of it is
  released, then walked again to release it (states S_KB_* check, S_KR_* release, S_KS_* splice).
- After a chunk, a pending interrupt ends the instruction with status PARTIAL, and the CREVOKE re-executes from its
  checks on the shorter run. A saved position may let the re-execution skip the forward scan (:44-51).
- So every record of the run is read at least twice (the scan and the chunk's check), and its release is a third
  visit. A long CREVOKE may span several executions.
- The paper's "in one pass over their records" describes the reference's model (cap_rev_tree.c walk_run's check and
  commit passes are two as well), not this hardware.
- CRENEW keeps the forward commit pass in list order in one execution (:43).

**The stale check precedes every write.**
- The kill path resolves the operand first (S_RS_R, S_RS_W, :473-489). A slot outside [min, next), an unreachable
  record, a generation other than the id's, or the retired generation answers status 1 (cause 25) and ends the
  operation.
- Every write of a CREVOKE comes later, from states reached only after S_RS_W: S_K_M_WR, S_KR_WR, the S_KS_* splice,
  S_K_SP_*, S_K_NODE*, and the header write-back S_H_Q* (the t_write sites at :628-810). The header states S_O_H* before
  S_RS only read.
- So a stale operand changes no record, as the paper says.
- What the sentence does not cover: a check that fails in a LATER chunk (a corrupted descendant) finds earlier
  chunks already released. "Every check of an operation precedes its first write" (:34) holds per chunk, not per
  instruction, since 4(b).

**Regions and munmap** (kernel).
- Each region's block is derived from R by root_derive, a CDERIVE (CV_DERIVE, funct7 0x51; sublet-table.c :174,
  :504-545). The loader grants the program's regions (sublet_grant_slot, :724-741), and mmap makes a block per mapping
  (sublet-blocks.c :244).
- munmap of a protected mapping goes through sublet_munmap (mm/mmap.c :2782-2783, ef8ee180f4fa0d69):
  - it resolves the handle to its block and inspects the reference's record (block_request, sublet-blocks.c :35-75,
    b3822f1594e23abc);
  - sublet_unmap_commit runs "immediately before detaching the VMAs" (:96-123; mm/mmap.c :2406);
  - it calls sublet_ref_revoke, which is an LDC of the kernel's slot followed by CREVOKE (CV_KILL, funct7 0x52;
    sublet-table.c :813-826), when the unmap removes the block's LAST pages (pages_last, :65-69).
- So the revoke precedes the pages' removal, as the paper says. An unmap of part of a region does not end the
  region's lifetime; the block stays live with fewer pages. The paper's "to free a whole region" is the case that
  revokes.
- The revoked block is dropped afterwards, so its address can never be reached through it again (request_finish,
  :124-133).

**"A dedicated mode".**
- On Line B, a protected program runs in ordinary U mode. The processor treats U as protected exactly when srevroot
  != 0 (csr_regfile.sv :3014, cap_data_ctx_o[0]; :161-162 names it "protected U (U, srevroot != 0)"), and the kernel
  sets srevroot per process.
- The capability mode of the earlier lines (CAPENTER, capmode) is gone under the Sublet format: capmode is tied to 0
  (:348-349) and CAPENTER is illegal at decode.
- So "a dedicated mode with user-space privileges" reads, on Line B, as "user mode with the process's lifetime table
  installed". Unprotected programs run in the same U mode with srevroot = 0. Whether to keep the word "mode" is the
  lead's call.

## Two more claims of item 2.8: the patch sizes and the reuse distances on the one-operand revisions (2026-12-01)

*RTL lane. Both are claims about the application ports rather than the core, settled at source: patch files are read
with `git show <rev>:<path>`, added lines counted by script (every `+` line inside a hunk, `+++` headers excluded),
patches cited by the first 16 hex digits of their sha256. The paper is the submitted ebc1700a and is not touched.*

| Paper (ebc1700a) | Claim | On the one-operand revisions | Evidence |
|---|---|---|---|
| 1, macros/results.tex :452-461 (\portAllocatorLinesMin/Max, \portAllocatorFilesMax) | the lifetime patch of each of eight allocators adds 51 to 349 lines, in one to six source files | **differs:** the counts describe the two-operand patches at dev ea9e89bea; on the one-operand revisions the raw counts run 27-391 (Fig. 10's tree) or 10-377 (dev). One to six files **holds** | the table below |
| 7, Other applications; Fig. 10 (figures/application-reuse.tex) | with the lifetime patch, each allocator reuses memory with the same distribution of reuse distances | **unproven**: the core cannot fail the patches' own lifetime instructions on these workloads, but mallocng's lifetimes, the twin's exact-bounds mode and memcached's cache path are not covered; not measured on silicon | the reading below |

**The patch sizes.**
- The macro comment says the counts were taken at dev ea9e89bea (9 Nov), "excluding measurement code and ablation
  controls". Its derivation (allocator-patch-sizes-2026-11-09/…) is in neither the paper repository nor llvm-capstone
  (paper commit 16da0477 adds only the macro), and the nested lane knows of no copy. So the exclusion rule is not
  reproduced here.
- At ea9e89bea the raw counts reproduce five of the eight exactly: FFmpeg 0003 51, CPython 0014 86, mruby 0008 111,
  memcached 0006 113, PostgreSQL 0003 150. The other three exceed the paper's figure: SQLite memsys5-block 143
  (paper 97), Perl 0001 134 (129), Wireshark wmem 0001 381 (349). That is the exclusion's effect, by an amount the
  sources do not let me rebuild.
- Those patches are the two-operand revisions (`capstone_cap_revoke_child(parent, child)`). Two conversions to the
  one-operand release `capstone_cap_release(child)` exist:
  - **Fig. 10's tree**, native-kernel-new-qemu 5060011844e: ae51452e2def (10 Nov), then 09ae0b73668d (14 Nov, "handle
    a failed CDERIVE and keep realloc failure-atomic"). These are the revisions Fig. 10's protected arms built (each
    `experiments/study/reuse-hooks/<program>/build*.sh` applies the port's patch, then its observer hooks), and the
    ones the five applications ran with on 904cd9c6b (nested-allocator-workloads.md, "Fig. 10's one-operand revisions").
  - **dev**: 51453c425543 (11 Nov; its message lists its own before/after counts), d23e661768f4 and 2794dc0fec22.

| allocator (patch) | ea9e89bea (paper) | 5060011844e, Fig. 10 | origin/dev 30469c90c4cc |
|---|---:|---:|---:|
| FFmpeg pools (buffer-pool 0003) | 51, 3 files (51) | 27, 3 files (df95e5a6105d5ea2) | 10, 3 files (92803845f626df3b) |
| CPython pymalloc (app 0014) | 86, 2 (86) | 103, 2 (fc63552d6c4d9eaf) | 80, 2 (ff1438e007c029c4) |
| SQLite memsys5 block port | 143, 1 (97) | 163, 1 (e028c8825ebd9f7e) | 132, 1 (508f9f53b0de3378) |
| SQLite memsys5 (Fig. 10's SQLite revision) | 115, 1 | 179, 1 (8fa2d094e4edc6a3) | 110, 1 (f96ee0329a08ba84) |
| mruby GC slots (0008) | 111, 1 (111) | 111, 1 (4a1314e3ab82f318) | 107, 1 (31c512ae806ba11b) |
| memcached slabs (app 0006) | 113, 4 (113) | 173, 4 (21d4aa200190f184) | 86, 4 (e9e12f62828d98e0) |
| Perl SV heads (sublet 0001; dev adds 0002, +46 in sv.c) | 134, 6 (129) | 130, 6 (83501a59ae08d54a) | 129, 6 (822a151fc30256e5); with 0002 175, 6 |
| PostgreSQL memory contexts (0003) | 150, 6 (150) | 314, 6 (65580ed310d4af7b) | 158, 6 (29b94c5a026e4fc4) |
| Wireshark wmem (0001) | 381, 3 (349) | 391, 3 (ca4ba97e22407f4a) | 377, 3 (bec33460c5eda855) |

- Read as the paper's sentence, "51 to 349 added lines": on Fig. 10's revisions the raw range is 27 (FFmpeg) to 391
  (Wireshark), and PostgreSQL doubles to 314 with 09ae0b73668d's failure handling, which is lifetime code, not
  measurement code. On dev it is 10 to 377. With the ea9e-era exclusions applied by difference (SQLite −46, Perl −5,
  Wireshark −32) the upper end would be about 359 (Fig. 10) or 345 (dev); that is an estimate, not a recount.
- "At most six files" holds at every revision (PostgreSQL and Perl, 6).
- PHP's zend-alloc layer (Fig. 10's eighth panel) is not among the paper's eight counted allocators: 40 lines, 1 file,
  unchanged across the three revisions (a3659dc0d9ed4ec4). SQLite is counted but not plotted in Fig. 10.

**The reuse distances on Line B.**
- Fig. 10 was measured on the one-operand revisions above, on the twin (p13 run-5/run-6: qemu-1b c55fcdd2…, kernel
  0133b9e21cd, trap route), not on b42c8c644. Reuse distance is an address property at the allocator, so Line B moves
  it only where a lifetime instruction's result differs between the twin and the core in a way the allocator sees.
- **What holds, from the core's source.**
  - The ports' own patches read a successful result's value in a few places (CPython 0014's block_requested reads
    end − base, :143-147; mruby and Perl read the base; PostgreSQL returns child + (start − base)). Each of those is a
    function of the request alone: the child's bounds are the requested ones and its cursor is the requested start
    (capstone_dyn_unit.anvil, CDERIVE_S).
  - Their branches are on failure, the untagged 0 of CDERIVE or CRENEW. FFmpeg (buffer.c, refstruct.c) and memcached's
    cache (do_cache_free) free a failed renew's object to the system allocator instead of the pool, which changes
    reuse; the others fail the request, raise the interpreter's out-of-memory, or end through g_error.
  - On b42c8c644 an untagged 0 comes only from the allocation decision's FAIL (capstone_sublet_life.sv :314-325;
    :494, :596): fewer free slots than the reserve and a table that cannot grow (can_grow = PAGED && !NOGROW &&
    cap < 2^31; slots up to SLOTS_HW = 2^31, :119; the header comment's 2^25 at :12-13 is stale). The kernel grows a
    context's table to node_max_pages, default 0 = 2^31 slots (sublet-table.c :51-58, :110, a working copy whose
    sha256 e94037ad98b917db matches the campaign kernel's file). The largest Fig. 10 workload makes 4.83 M allocations.
  - CRENEW renews in place unless the next generation reaches 2^32 − 1 (:487-488); in place it has no allocation
    decision, cannot fail, and returns its operand with only the record id changed. The other exits (depth limit
    cause 30, a corrupt table cause 29) fault rather than return 0 and are not reached here.
  - So the patches' own lifetime instructions cannot take a failure branch on b42c8c644 in these workloads.
- **What is not shown (why the verdict is UNPROVEN, not HOLDS).**
  - **The census is incomplete.** PHP's panel gets its lifetimes from mallocng (zend-cap-mode.c heap_issue/heap_end,
    :149 and :198, through mallocng's heap_sublet), not from its 40-line patch, and FFmpeg's pool entries are
    lifetimes mallocng created. mallocng's own sublet sites, and the kernel's block placement, were not read.
  - **Inexact children.** b42c8c644 refuses a CDERIVE it cannot bound exactly with cause 29, always. The twin's
    representability checks depend on its x-capstone-exact-bounds option, default off (capstone-qemu 9289114e06
    cpu.c :2021; e.g. op_helper.c :788-795, where an unrepresentable cursor on a move gives a scalar only with the
    option off). Which mode Fig. 10's runs used is in their configuration on p13 only. The ports round their own requests unconditionally (memcached slabs.c,
    PostgreSQL 0003 :746/:754, Wireshark :176/:204/:439; CPython, mruby and Perl children are under 4 KiB, where the
    format is exact), but mallocng and the kernel's placement (which branches on copyable_exact_bounds,
    sublet-table.c :44) are not covered.
  - **The figure's own data does not show "no failure on the twin" for memcached.** Its panel's boundary is the slab
    allocator, while the renew whose failure changes reuse is in cache.c, so the identical slab totals (60,352 /
    47,276) say nothing about that path; and its curve moves at 4 of 23 edges (edge 1: 71.2056 stock, 71.2918
    protected). CPython's moves at 22 of 23 (by 1e-4 pp at edge 1). Only FFmpeg, Perl and Wireshark are identical at
    every edge. Each arm is one repetition, and memcached's slab mover is timing-dependent, so determinism, which
    "by construction" assumes, is not shown either.
  - The five applications' silicon runs on 904cd9c6b (ba26257f256a) checked answers, not reuse distances.
- **What would settle it:** the run-5/run-6 QEMU `-cpu` string (exact-bounds mode) from p13; a read of mallocng's
  sublet sites; a second twin repetition of memcached (its noise floor). A reuse run on silicon is not needed if those
  three come back clean.
- **Withdrawn before landing:** the first cut of this section (lane commit 2313c47fb632) said HOLDS by construction,
  and read memcached's identical totals as evidence that its renew never failed. The claim-auditor found both the
  boundary mismatch and the moved edges.
