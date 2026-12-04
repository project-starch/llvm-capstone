# See LICENSE for license details.
# Instruction names are lower case in comments because this file goes through cpp (a macro name followed by a parenthesis is a call).
#*****************************************************************************
# b5b2-crvc.S -- stage 2, option B: the CRVC decode mode on Line B (2026-11-26)
#-----------------------------------------------------------------------------
#
# The mode (llvm-capstone compiler/stage2-trap-spec cec9f6b8cea9): bit 0 of the srevroot write loads csr_regfile's
# crvc_q, read back in srevroot's bit 0. It is effective only in protected U (crvc_q && cap_data_ctx[0]). Under it,
# compressed_decoder.sv expands eight 16-bit slots to their 32-bit Capstone instructions, with the encodings of the
# twin's capstone-qemu 05706b2e11 insn16-crvc.decode. The words below come from a generator (crvc-words.py) that is
# checked against that table, and decoded back through it.
# Shape: b5b2-genlim.S's paged table and CSMINT's root {0,3} over page_a in x26. M copies the root into x2/sp,
# x3/gp, x8/s0 and x9/s1 (MOVC), sets x14/a4 = 0x40, turns FS off, then enters the code under test with an xRET.
#   default   srevroot = tbl | 1, mret into U. The FIRST instruction after the mret is a CRVC form (c.movc): the
#             spec's flush check, with no gap between the mode's change and its first use. Then each form is run
#             beside its own 32-bit expansion on the same inputs, and the two results compared by LCC fields 1-5 and 8
#             (type, cursor, start, end, perms, id). Each form that differs ORs its value into x27/s11:
#               0x1 c.movc   0x2 c.cincoffset16sp 64   0x4 c.stcsp 32(sp) (read back by ldc)   0x8 c.ldcsp 32(sp)
#               0x10 c.stc 16(s0) (read back by ldc)  0x20 c.ldc 16(s0)   0x40 c.scc a2, gp, a1   0x80 c.cincoffset a2, a4
#             Then the three words that are illegal IN the mode: Q0 100 100 with [6:5] = 01, c.ldcsp rd = 0, and
#             c.cincoffset16sp nzimm = 0.
#   CV_SRET   M enters S with srevroot = tbl. S writes srevroot = tbl | 1 and srets into the same U code: the spec's
#             second flush check, a mode change in S followed at once by its first use in U.
#   CV_OFF    srevroot = tbl (bit 0 clear), mret into U: the eleven words decode as RV64GC + Zcb. With FS off, the four
#             FP slots are illegal, the three Q0 100 forms are illegal (Zcb takes only 000..011), c.cincoffset16sp is
#             C.LUI x0, a HINT (no trap, sp unchanged), and the three bad words are illegal (c.fldsp f0 and
#             c.lui x0, 0).
#   CV_SMODE  srevroot = tbl | 1 but the code runs in S: not protected U, so it decodes as CV_OFF does.
# The M handler counts every trap other than an ecall in x28/t3, keeps the last cause in x29/t4, and skips the
# trapping instruction by its own length (2 or 4, from its low bits).
# Register use, both spellings: the code under test keeps x2/sp, x3/gp, x8-x15/s0-s1/a0-a5, x27/s11 and x7/t2
#   (LCC temporaries t2 and a5); the M handler uses t0/x5, t1/x6, t3/x28, t4/x29 and its continuation t5/x30.
# Prints: x27 (the mismatch mask), the trap count, the last cause, sp's cursor minus page_a, srevroot read back xor tbl.
# PRE-REGISTERED (2026-11-26, written before any run), on capstone-ariane stage2-crvc (b42c8c644 + the CRVC change),
#   memory delay 12:
#   default   0x0 0x3 0x2 0x40 0x1   (every form equals its expansion; three in-mode illegal words; sp moved by 64; bit
#                                     0 read back)
#   CV_SRET   0x0 0x3 0x2 0x40 0x1   (the same: the mode written in S is in force at U's first instruction)
#   CV_OFF    0x0 0xa 0x2 0x0 0x0    (ten illegal words, the HINT does nothing, bit 0 clear)
#   CV_SMODE  0x0 0xa 0x2 0x0 0x1    (the bit set, standard decode outside protected U)
#   FIRST CUT (588031d52, s2pre-wt .sup/crvc1, dirty=no): CV_OFF and CV_SMODE read exactly as above; default and
#     CV_SRET did not build (ld: "can't relax section" at the trap handler's .align, after the odd .hword count).
#     Fixed by .option norelax, which changes no prediction; all four re-run.
#   SECOND CUT (22a70d802, .sup/crvc2): CV_OFF and CV_SMODE as above again; default and CV_SRET read
#     0x0 0xd 0x2 0x40 0x1, VOID by the rule below: the ten extra traps are cause 24 on LCC selectors 2-5 and 8 of
#     c.scc's comparison. Both c.scc and its 32-bit SCC gave the same untagged 0x40, because a4 = 0x40 lies outside gp's
#     region, so LCC could not compare them field by field. My test's error. The other seven forms' comparisons ran
#     with no trap and all matched. THIRD CUT (pre-registered before its run, the same vectors): c.scc takes a1 = page_a
#     + 0x40, inside gp's region (W_SCC regenerated and decoded back through the twin's table).
#   THE MODE-BIT FLUSH MONITOR (csr_regfile.sv, SUP_TRACE only; pre-registered 2026-11-26 before its run): CRVC-CHANGE
#     prints every change of crvc_q, and CRVC-NOFLUSH must never fire (a change in a cycle that does not flush).
#     Predicted CRVC-CHANGE counts: default 2 (0->1 at M's write, 1->0 at the end), CV_SRET 2 (S's write, the end),
#     CV_OFF 0, CV_SMODE 2. CRVC-NOFLUSH 0 in every arm.
#     Positive control: the default arm built with +CRVC_SIM_NOFLUSH (the write does not flush) must print CRVC-NOFLUSH
#     at least once. Its vector is not graded: the mret flushes anyway.
#   THIRD CUT READ (f58269873, .sup/crvc3, dirty=no): AS PRE-REGISTERED, all four arms.
#     default 0x0 0x3 0x2 0x40 0x1, CV_SRET the same, CV_OFF 0x0 0xa 0x2 0x0 0x0, CV_SMODE 0x0 0xa 0x2 0x0 0x1.
#     The traps are exactly the predicted words: in the mode only 0x90b0, 0x3002 and 0x6001; outside it the ten words
#     other than the C.LUI x0 HINT 0x6021.
#   MONITOR READ (be20216e7, .sup/crvcmon and .sup/crvcmut, dirty=no): AS PRE-REGISTERED.
#     CRVC-CHANGE 2 / 2 / 0 / 2 and CRVC-NOFLUSH 0 in every arm, with the vectors as the third cut.
#     The +CRVC_SIM_NOFLUSH control prints CRVC-NOFLUSH twice, so the monitor fires.
#   GATES on be20216e7: rtl-lint-gate PASS, every counter equal to b42c8c644's (LATCH 44, MULTIDRIVEN 3, UNOPTFLAT 39,
#     BLKSEQ 2, UNDRIVEN 24, UNUSEDSIGNAL 831, CASEOVERLAP 2, SELRANGE 100); 39 loop names, equal to the reference.
#     The Line B regression, 57 tests (the B5b-2 list's 40 and the B5b-1 list's 17), against .sup/pf and .sup/pf1
#     (7861abcfa, whose core and testbench equal b42c8c644's): 56 equal in every reading and retired count.
#     b5b2-mwrite differs at readings 1 and 4, by the spec's own change (its header, on this branch).
#   VOID: a run whose trap count includes a trap on a 32-bit instruction or on an LCC (the mask would then say nothing),
#   read from the trace's exception lines.
#define W_MOVC 0x9090
#define W_C16SP 0x6021
#define W_STCSP 0xb026
#define W_LDCSP 0x3582
#define W_STC 0xa804
#define W_LDC 0x280c
#define W_SCC 0x9590
#define W_CINC 0x9a18
#define W_BAD65 0x90b0
#define W_LDCSP0 0x3002
#define W_C16SP0 0x6001
#include "riscv_test.h"
#include "test_macros.h"
#include "asm_insn.h"

#define SREVROOT 0x5C1

#define CS_MINT_INTO(REG, LO, HI) \
  .pushsection .data; .balign 16; 77: .zero 64; .popsection; \
  lla a0, 77b; lla a3, LO; sd a3, 0(a0); lla a4, HI; sd a4, 8(a0); li a5, 0x10f; sd a5, 16(a0); \
  sd a3, 24(a0); sd x0, 32(a0); sd x0, 40(a0); addi a5, a0, 48; .insn r 0x5B, 0x1, 0x50, a3, a5, a0; LDC(REG, a5, 0)

.option norvc
.option norelax                # the .hword forms leave 2-mod-4 offsets that ld cannot relax across an .align
.section .text.init
.globl _start
_start:
li gp, 1
lla t0, trap_handler
csrw mtvec, t0
csrw mcause, x0
csrw medeleg, x0
csrw mideleg, x0
csrw mie, x0
csrw satp, x0
li t0, -1
srli t0, t0, 10
csrw pmpaddr0, t0
li t0, 0x1f
csrw pmpcfg0, t0
# ---------------------------------------------------------------- the table: b5b2-mtrap.S's
lla s8, tbl
li t0, 3
slli t0, t0, 62
ori t0, t0, 512
sd t0, 0(s8)
li t0, 256
sd t0, 8(s8)                   # next 256: page 0 taken
sd x0, 16(s8)
li t0, 4
sd t0, 24(s8)
li t0, 0x32454741
slli t0, t0, 32
li t1, 0x50444f4e
or t0, t0, t1
sd t0, 32(s8)
sd x0, 40(s8)
sd x0, 48(s8)
sd x0, 56(s8)
lla t0, pg_d1
sd t0, 64(s8)
lla t1, pg_d1
lla t0, pg_d2
sd t0, 0(t1)
lla t1, pg_d2
lla t0, pg_rp0
sd t0, 0(t1)
lla t0, pg_rp1
sd t0, 8(t1)                   # directory 2 [1] -> record page 1
li t0, -1
slli t0, t0, 32
lla t1, pg_rp0
li t2, 512
1:
sd t0, 8(t1)
addi t1, t1, 16
addi t2, t2, -1
bnez t2, 1b
lla t1, pg_rp0
li t0, 6
slli t0, t0, 34
sd t0, 48(t1)
sd x0, 56(t1)
li t0, 5
slli t0, t0, 34
ori t0, t0, 8
sd t0, 96(t1)
li t0, 6
sd t0, 104(t1)
li t0, 4
slli t0, t0, 34
ori t0, t0, 8
sd t0, 80(t1)
li t0, 12
li t2, 1
slli t2, t2, 62
or t0, t0, t2
sd t0, 88(t1)
li t0, 8
sd t0, 64(t1)
li t0, 10
sd t0, 72(t1)

CS_MINT_INTO(x26, page_a, page_a_end)
ld a3, 8(a5)
srli a4, a3, 1
li a0, 0x7fffffff
and a4, a4, a0
li a0, 3
bne a4, a0, kit_key_bad
srli a4, a3, 32
bnez a4, kit_key_bad
j kit_key_ok
kit_key_bad:
li a0, 0x6b657962616420
CAPPRINT(a0)
RVTEST_PASS
kit_key_ok:
li x28, 0

li x29, 0
li x27, 0
MOVC(x2, x26)
MOVC(x3, x26)
MOVC(x8, x26)
MOVC(x9, x26)
li x14, 0x40
li t0, 0x6000
csrc mstatus, t0               # FS off: in the standard decode the FP slots are illegal
lla t0, tbl
#if !defined(CV_OFF) && !defined(CV_SRET)
ori t0, t0, 1                  # the mode's bit
#endif
csrw SREVROOT, t0
li t0, 0x1800
csrc mstatus, t0
#if defined(CV_SRET) || defined(CV_SMODE)
li t0, 0x800
csrs mstatus, t0               # MPP = S
#endif
#ifdef CV_SRET
lla t0, s_entry
#else
lla t0, code_part
#endif
csrw mepc, t0
lla x30, m_after
mret

m_after:
CAPPRINT(x27)                  # the mismatch mask
CAPPRINT(x28)                  # traps
CAPPRINT(x29)                  # the last cause
lla t0, page_a
sub t0, x7, t0
CAPPRINT(t0)                   # sp's cursor minus page_a
csrr t0, SREVROOT
lla t1, tbl
xor t0, t0, t1
CAPPRINT(t0)                   # srevroot read back, xor tbl: the mode's bit
csrw SREVROOT, x0
RVTEST_PASS

#ifdef CV_SRET
.align 4
s_entry:
  lla t0, tbl
  ori t0, t0, 1
  csrw SREVROOT, t0            # the mode is set in S ...
  lla t0, code_part
  csrw sepc, t0
  li t0, 0x100
  csrc sstatus, t0             # SPP = U
  sret                         # ... and the next instruction is U's first, a CRVC form
#endif

/* compare two capabilities by LCC fields 1-5 and 8; a difference sets BIT in x27 */
.macro CMPF ra, rb, f, bit
  LCC(x7, \ra, \f)
  LCC(x15, \rb, \f)
  beq x7, x15, 91f
  ori x27, x27, \bit
91:
.endm
.macro CMP ra, rb, bit
  CMPF \ra, \rb, x1, \bit
  CMPF \ra, \rb, x2, \bit
  CMPF \ra, \rb, x3, \bit
  CMPF \ra, \rb, x4, \bit
  CMPF \ra, \rb, x5, \bit
  CMPF \ra, \rb, x8, \bit
.endm

.align 4
code_part:
  .hword W_MOVC                # c.movc x12, x9: the first instruction after the xRET
#if !defined(CV_OFF) && !defined(CV_SMODE)
  MOVC(x13, x9)
  CMP x12, x13, 1
  MOVC(x13, x2)
  CINCOFFSETIMM(x13, x13, 64)
  .hword W_C16SP               # c.cincoffset16sp 64
  CMP x2, x13, 2
  .hword W_STCSP               # c.stcsp x9, 32(sp)
  LDC(x10, x2, 32)
  CMP x10, x9, 4
  .hword W_LDCSP               # c.ldcsp x11, 32(sp)
  CMP x11, x10, 8
  .hword W_STC                 # c.stc x9, 16(x8)
  LDC(x10, x8, 16)
  CMP x10, x9, 16
  .hword W_LDC                 # c.ldc x11, 16(x8)
  CMP x11, x10, 32
  lla x11, page_a
  addi x11, x11, 0x40          # an address inside gp's region: SCC's result stays a capability
  SCC(x13, x3, x11)
  .hword W_SCC                 # c.scc x12, gp, x11
  CMP x12, x13, 64
  MOVC(x12, x9)
  MOVC(x13, x9)
  CINCOFFSET(x13, x13, x14)
  .hword W_CINC                # c.cincoffset x12, x14
  CMP x12, x13, 128
#else
  .hword W_C16SP, W_STCSP, W_LDCSP, W_STC, W_LDC, W_SCC, W_CINC
#endif
  .hword W_BAD65, W_LDCSP0, W_C16SP0
  LCC(x7, x2, x2)              # sp's cursor, for M
  ecall

.align 4
trap_handler:
  csrr t0, mcause
  li t1, 8
  beq t0, t1, 1f
  li t1, 9
  beq t0, t1, 1f
  mv x29, t0
  addi x28, x28, 1
  csrr t0, mepc
  lhu t1, 0(t0)
  andi t1, t1, 3
  xori t1, t1, 3
  addi t0, t0, 2
  bnez t1, 2f
  addi t0, t0, 2               # a 32-bit instruction
2:
  csrw mepc, t0
  mret
1:
  jr x30

.align 12
img_end:
RVTEST_CODE_END

  .data
RVTEST_DATA_BEGIN
.balign 16
results: .zero 64
.align 12
page_a:
  .zero 4096
page_a_end:
.align 12
tbl:
  .zero 4096
pg_d1:
  .zero 4096
pg_d2:
  .zero 4096
pg_rp0:
  .zero 4096
pg_rp1:
  .zero 4096
tbl_end:
RVTEST_DATA_END
