# See LICENSE for license details.
# Instruction names are lower case in comments because this file goes through cpp (a macro name followed by a
# parenthesis is a call).
#
#*****************************************************************************
# b5b2-f1hazard.S -- F1 (gap batch, 2026-12-03): a capability FLU op that hands rs1 back unchanged no longer claims rs1,
# forwards it or writes it at commit (CAPSTONE_FLU_NOCLAIM, issue_read_operands.sv flu_rs1_kept). This test reads what
# that may NOT change: every value a younger instruction reads from rs1, on the shapes the change opens up.
#-----------------------------------------------------------------------------
#
# M mode, the debug-mint scaffold for the capabilities (CAPCREATE/CAPTYPE/CAPBOUND/CAPPERM; no CAPENTER, illegal on Line
# B). s2 = NONLIN capability over [buf, buf + 4096) with every right, cursor buf; s6 keeps a copy for the restores. The
# words at buf + 0/8/16/24 are 0x1111/0x2222/0x3333/0x4444. a5 = buf as an integer. Each arm prints one value (CAPPRINT);
# the last print is the trap count.
#   P0  s2's cursor (= buf)
#   A1  cincoffsetimm t1, s2, 8; ld s2, 0(a5); read s2          younger LOAD writer of rs1 after a kept op: 0x1111
#   A2  cincoffsetimm t1, s2, 8; addi s2, x0, 0x55; read s2     younger ALU writer, back to back: 0x55
#   A3  cincoffsetimm t1, s2, 8; read s2; read t1               no writer: buf, then buf + 8
#   A4  movc t1, s2; ld s2, 8(a5); read s2                      MOVC kept (NONLIN), younger load writer: 0x2222
#   A5  movc t1, s2; cincoffsetimm t2, s2, 16; ld through t2    a capability op reading the kept rs1: 0x3333
#   A6  scc t1, s2, a6 (a6 = buf + 24); read s2; ld through t1  SCC kept: buf, then 0x4444
#   A7  CAPTYPE s3 LINEAR; cincoffsetimm t1, s3, 8; read s3     the claim still fires: s3 nulled, cursor 0
#   A8  CAPTYPE s3 LINEAR; movc t1, s3; read s3                 MOVC of a LINEAR source: 0
#   A9  CAPTYPE s3 SEALED; movc t1, s3; read s3                 MOVC of a SEALED source (the DYN unit's type): 0
#   A10 CAPTYPE s3 LINEAR; scc t1, s3, a6; read s3              SCC of a LINEAR authority: 0
#   A11 cincoffset t1, s2, a7 (a7 = 8); ld s2, 16(a5); read s2  register form, younger load writer: 0x3333
#   A12 cincoffsetimm s7, s7, 8 (s7 = copy of s2); read s7      rd == rs1, the single write is rd's: buf + 8
#   A13 shrinkto t1, s2, 64; ld s2, 24(a5); read s2             SHRINKTO kept, younger load writer: 0x4444
#   A14 t3 = 0x100 (untagged); cincoffsetimm t1, t3, 8; addi t3, x0, 0x77; read t3; read t1
#                                                                  the CHERI integer branch (an untagged rs1 now claims
#                                                                  nothing), younger writer: 0x77, then 0x108
#       (A14 added 2026-12-03 after the claim-auditor's test-gap finding, before its first run.)
#   traps: 0
# PREDICTED (before any run): every value above, identical with CAPSTONE_FLU_NOCLAIM on (the tree's default) and off
# (+define+CAPSTONE_NO_FLU_NOCLAIM, b42c8c644's behaviour). Only the cycle count may differ between the two.
#include "riscv_test.h"
#include "test_macros.h"
#include "asm_insn.h"
#ifdef CAP_MINT_CSMINT
/* Bare kit (silicon has no debug-mint scaffold): CSMINT through a descriptor {base, end, perms 0x10f, cursor = base, 0, 0}
   and a private granule, then an M ldc of it; the loaded capability decodes NONLIN with every right (as b5b2-ldcexc2.S).
   Clobbers a0, a3, a4; leaves a5 = buf, as the tests have it. The arms that need CAPTYPE to LINEAR or SEALED are simulation-only. */
#define CS_MINT_INTO(REG, LO, HI) \
  .pushsection .data; .balign 16; 77: .zero 64; .popsection; \
  lla a0, 77b; lla a3, LO; sd a3, 0(a0); lla a4, HI; sd a4, 8(a0); li a5, 0x10f; sd a5, 16(a0); \
  sd a3, 24(a0); sd x0, 32(a0); sd x0, 40(a0); addi a5, a0, 48; .insn r 0x5B, 0x1, 0x50, a3, a5, a0; LDC(REG, a5, 0)
#define MINT_BUF(REG) CS_MINT_INTO(REG, buf, buf_end); lla a5, buf
#else
#define MINT_BUF(REG) \
  CAPCREATE(REG); li t0, CAP_TYPE_NONLIN; CAPTYPE(REG, t0); lla a2, buf; li t1, 4096; add a3, a2, t1; \
  CAPBOUND(REG, a2, a3); li t0, CAP_PERM_ALL; CAPPERM(REG, t0)
#endif

#define SHRINKTO(rd, rs, imm) .insn i 0x5b, 0x0, rd, rs, imm
#define RESTORE MOVC(s2, s6)

.option norvc
.section .text.init
.globl _start
_start:
  li   gp, 1
  csrwi mie, 0
  la   t0, trap_handler
  csrw mtvec, t0
  li   s11, 0

  lla  a5, buf
  li   t0, 0x1111
  sd   t0, 0(a5)
  li   t0, 0x2222
  sd   t0, 8(a5)
  li   t0, 0x3333
  sd   t0, 16(a5)
  li   t0, 0x4444
  sd   t0, 24(a5)

  MINT_BUF(s2)
  MOVC(s6, s2)
  addi a6, a5, 24
  li   a7, 8

  addi a0, s2, 0
  CAPPRINT(a0)                  # P0

  CINCOFFSETIMM(t1, s2, 8)      # A1
  ld   s2, 0(a5)
  addi a0, s2, 0
  CAPPRINT(a0)
  RESTORE

  CINCOFFSETIMM(t1, s2, 8)      # A2
  addi s2, x0, 0x55
  addi a0, s2, 0
  CAPPRINT(a0)
  RESTORE

  CINCOFFSETIMM(t1, s2, 8)      # A3
  addi a0, s2, 0
  addi a1, t1, 0
  CAPPRINT(a0)
  CAPPRINT(a1)

  MOVC(t1, s2)                  # A4
  ld   s2, 8(a5)
  addi a0, s2, 0
  CAPPRINT(a0)
  RESTORE

  MOVC(t1, s2)                  # A5
  CINCOFFSETIMM(t2, s2, 16)
  ld   a0, 0(t2)
  CAPPRINT(a0)

  SCC(t1, s2, a6)               # A6
  addi a0, s2, 0
  ld   a1, 0(t1)
  CAPPRINT(a0)
  CAPPRINT(a1)

#ifndef CAP_MINT_CSMINT
  MOVC(s3, s6)                  # A7 (A7-A10 simulation only: CAPTYPE)
  li   t0, CAP_TYPE_LIN
  CAPTYPE(s3, t0)
  CINCOFFSETIMM(t1, s3, 8)
  addi a0, s3, 0
  CAPPRINT(a0)

  MOVC(s3, s6)                  # A8
  li   t0, CAP_TYPE_LIN
  CAPTYPE(s3, t0)
  MOVC(t1, s3)
  addi a0, s3, 0
  CAPPRINT(a0)

  MOVC(s3, s6)                  # A9
  li   t0, CAP_TYPE_SEALED
  CAPTYPE(s3, t0)
  MOVC(t1, s3)
  addi a0, s3, 0
  CAPPRINT(a0)

  MOVC(s3, s6)                  # A10
  li   t0, CAP_TYPE_LIN
  CAPTYPE(s3, t0)
  SCC(t1, s3, a6)
  addi a0, s3, 0
  CAPPRINT(a0)
#endif

  CINCOFFSET(t1, s2, a7)        # A11
  ld   s2, 16(a5)
  addi a0, s2, 0
  CAPPRINT(a0)
  RESTORE

  MOVC(s7, s6)                  # A12
  CINCOFFSETIMM(s7, s7, 8)
  addi a0, s7, 0
  CAPPRINT(a0)

  SHRINKTO(t1, s2, 64)          # A13
  ld   s2, 24(a5)
  addi a0, s2, 0
  CAPPRINT(a0)
  RESTORE

  li   t3, 0x100                # A14
  CINCOFFSETIMM(t1, t3, 8)
  addi t3, x0, 0x77
  addi a0, t3, 0
  addi a1, t1, 0
  CAPPRINT(a0)
  CAPPRINT(a1)

  CAPPRINT(s11)                 # trap count
  CAP_PASS(s0)

.align 4
trap_handler:
  addi s11, s11, 1
  csrr t0, mepc
  addi t0, t0, 4
  csrw mepc, t0
  mret

RVTEST_CODE_END
  .data
RVTEST_DATA_BEGIN
.align 12
buf:
  .zero 4096
buf_end:
RVTEST_DATA_END
