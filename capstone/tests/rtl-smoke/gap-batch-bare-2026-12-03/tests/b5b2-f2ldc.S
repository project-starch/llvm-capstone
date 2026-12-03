# See LICENSE for license details.
# Instruction names are lower case in comments because this file goes through cpp (a macro name followed by a
# parenthesis is a call).
#
#*****************************************************************************
# b5b2-f2ldc.S -- F2 (gap batch, 2026-12-03): under CAPSTONE_LDC_PIPE an LDC pops at its tag like a plain load instead
# of holding the load unit until its data returns (load_unit.sv LDC_HOLD). This test reads what that may NOT change:
# every value an LDC returns and every value a younger access reads around it, with LDCs overlapping each other, plain
# loads and stores.
#-----------------------------------------------------------------------------
#
# M mode, the debug-mint scaffold for the capability (no CAPENTER, illegal on Line B). s2 = NONLIN capability over
# [buf, buf + 4096), every right, cursor buf. Setup stores s2 with its cursor at buf + 256 + 16 i into granule i of
# buf (i = 0..7, stc through the integer base a5 = buf), and the words 0xA0 + i at buf + 256 + 16 i. Each arm prints one
# value (CAPPRINT); the last print is the trap count.
#   B1  ldc t0, 0(a5); ldc t1, 16(a5); ld through each             back-to-back LDCs, each used: 0xA0, 0xA1
#   B2  ldc t0, 32(a5); ld a0, 32(a5)                              an LDC then a plain load of its first doubleword:
#                                                                  the stored cursor's address (buf + 256 + 32)
#   B3  ldc t0, 48(a5); sd x0, 48(a5); ld a0, 48(a5); ld through t0 a younger store to the LDC's granule: 0, then 0xA3
#   B4  ldc t0, 64(a5); cincoffsetimm t1, t0, 8; stc t1, 512(a5); ldc t2, 512(a5); read t2
#                                                                  LDC -> FLU -> STC -> LDC: buf + 256 + 64 + 8
#   B5  8 ldc of granules 0..7 back to back, then a ld through each, summed: 0xA0 + ... + 0xA7 = 0x51C, except
#       granule 3, whose capability B3 cleared: its ldc returns the integer 0, and the ld through it is skipped (sum of
#       the other seven: 0x479); the arm prints the sum and the untagged ldc's value (0)
#   traps: 0
# PREDICTED (before any run): every value above, identical with CAPSTONE_LDC_PIPE on (the tree's default) and off
# (+define+CAPSTONE_NO_LDC_PIPE, b42c8c644's hold). Only the cycle count may differ between the two.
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
.section .text.init
.globl _start
_start:
  li   gp, 1
  csrwi mie, 0
  la   t0, trap_handler
  csrw mtvec, t0
  li   s11, 0

  lla  a5, buf
  MINT_BUF(s2)

  # granule i of buf <- s2 with cursor buf + 256 + 16 i; word at buf + 256 + 16 i <- 0xA0 + i
  li   t2, 0
  li   t3, 8
1:
  slli t4, t2, 4                # 16 i
  addi t5, t4, 256
  add  t6, a5, t5               # buf + 256 + 16 i
  addi a0, t2, 0xA0
  sd   a0, 0(t6)
  CINCOFFSET(s3, s2, t5)        # cursor buf + 256 + 16 i
  add  t6, a5, t4               # granule i
  STC(t6, s3, 0)
  addi t2, t2, 1
  bne  t2, t3, 1b

  LDC(t0, a5, 0)                # B1
  LDC(t1, a5, 16)
  ld   a0, 0(t0)
  ld   a1, 0(t1)
  CAPPRINT(a0)
  CAPPRINT(a1)

  LDC(t0, a5, 32)               # B2
  ld   a0, 32(a5)
  CAPPRINT(a0)

  LDC(t0, a5, 48)               # B3
  sd   x0, 48(a5)
  ld   a0, 48(a5)
  ld   a1, 0(t0)
  CAPPRINT(a0)
  CAPPRINT(a1)

  LDC(t0, a5, 64)               # B4
  CINCOFFSETIMM(t1, t0, 8)
  STC(a5, t1, 512)
  LDC(t2, a5, 512)
  addi a0, t2, 0
  CAPPRINT(a0)

  LDC(s3, a5, 0)                # B5
  LDC(s4, a5, 16)
  LDC(s5, a5, 32)
  LDC(s6, a5, 48)
  LDC(s7, a5, 64)
  LDC(s8, a5, 80)
  LDC(s9, a5, 96)
  LDC(s10, a5, 112)
  ld   t0, 0(s3)
  ld   t1, 0(s4)
  add  a0, t0, t1
  ld   t0, 0(s5)
  add  a0, a0, t0
  ld   t0, 0(s7)
  add  a0, a0, t0
  ld   t0, 0(s8)
  add  a0, a0, t0
  ld   t0, 0(s9)
  add  a0, a0, t0
  ld   t0, 0(s10)
  add  a0, a0, t0
  addi a1, s6, 0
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
