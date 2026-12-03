# See LICENSE for license details.
# Instruction names are lower case in comments because this file goes through cpp (a macro name followed by a
# parenthesis is a call).
#
#*****************************************************************************
# b5b2-auipcgp-smoke.S -- the RTL lane's smoke of the auipcgp decode (gap batch, 2026-12-03; isa.md:76-98): custom-1
# 0x2b U-type, `auipcgp rd, imm20` = `scc rd, x3, pc + (imm20 << 12)`. The compiler lane writes the directed test;
# this one only shows the decode does what the definition says before that test exists.
#-----------------------------------------------------------------------------
#
# M mode, the debug-mint scaffold for gp (no CAPENTER, illegal on Line B). gp = NONLIN capability over [buf, buf + 4096),
# every right. buf holds 0x5a5a at +0. Encoded with .insn u 0x2b (the default-flag assembler has no auipcgp).
#   S1  auipcgp a0, %pcrel_hi(buf): a0's cursor = buf
#   S2  ld through a0: 0x5a5a
#   S3  lla t0, buf; scc a3, gp, t0; a3's cursor = buf (the definition's twin), and S1 - S3 = 0
#   S4  auipcgp a5, 0x80000 (bit 19 set) at L, auipc t1, 0 at L + 4: a5 - (t1 - 4 - 0x80000000) = 0 (sign extension)
#   S5  gp LINEAR: auipcgp s4, %pcrel_hi(buf) moves gp (SCC's LINEAR rule, rd != x3): gp reads 0 after it
#   traps: 0
# PREDICTED (before any run): buf, 0x5a5a, buf, 0, 0, 0, 0 traps with CAPSTONE_AUIPCGP on (the default). With
# +define+CAPSTONE_NO_AUIPCGP every auipcgp is illegal: the handler skips each, so S1/S3's difference and S4 read garbage
# and the trap count is 3 (the control that the arm exercises the decode).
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

.option norvc
.option norelax
.section .text.init
.globl _start
_start:
  csrwi mie, 0
  la   t0, trap_handler
  csrw mtvec, t0
  li   s11, 0

  lla  a5, buf
  li   t0, 0x5a5a
  sd   t0, 0(a5)

  MINT_BUF(gp)
  MOVC(s6, gp)                  # a copy for S5

  li   a0, 0
1:
  .insn u 0x2b, a0, %pcrel_hi(buf)      # S1
  addi a1, a0, 0
  CAPPRINT(a1)
  ld   a2, 0(a0)                         # S2
  CAPPRINT(a2)
  lla  t0, buf                           # S3
  SCC(a3, gp, t0)
  addi a4, a3, 0
  CAPPRINT(a4)
  sub  a4, a1, a4
  CAPPRINT(a4)

  li   a5, 0
2:
  .insn u 0x2b, a5, 0x80000              # S4
  auipc t1, 0
  addi t1, t1, -4
  li   t2, 1
  slli t2, t2, 31
  sub  t1, t1, t2
  sub  a6, a5, t1
  CAPPRINT(a6)

#ifndef CAP_MINT_CSMINT
  MOVC(gp, s6)                           # S5 (simulation only: CAPTYPE)
  li   t0, CAP_TYPE_LIN
  CAPTYPE(gp, t0)
  .insn u 0x2b, s4, %pcrel_hi(buf)
  addi a0, gp, 0
  CAPPRINT(a0)
#endif

  CAPPRINT(s11)                          # trap count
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
