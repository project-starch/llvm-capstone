# sstc-lag.S -- does a stale STIP survive a stimecmp write long enough to be taken? (runtime's question, 2026-12-02)
# STIP on the Sstc cores is registered twice after the compare: stimecmp_q (write) -> stip_q (mtime_q >= stimecmp_q) ->
# mip_q, so after `csrw stimecmp, <future>` mip.STIP keeps its old level for a few cycles. Each arm below starts with STIP
# stale-high (stimecmp = 0, sip.STIP polled to 1, SIE and STIE clear), then programs a FAR-future stimecmp the way
# Linux 6.4.14's riscv_clock_next_event does (csrs sie,STIE then csrw stimecmp) and opens the S interrupt k nops later.
# Any S-timer interrupt taken after that is spurious: the compare is far in the future.
# The S handler (Linux's riscv_timer_interrupt shape) counts in s2, clears sie.STIE, and srets.
# Result: gp = 0xA << 20 | bits, ended through RVTEST_FAIL (tohost = gp << 1 | 1); the testharness prints it.
#  bit 0      P: positive control -- stale STIP, SIE=1, then set STIE: the interrupt IS taken (expect 1)
#  bit 1      N: negative control -- future written 200 nops before opening: not taken (expect 0)
#  bits 2-8   csrsi sstatus,SIE  k = 0,1,2,3,4,6,8 nops after the stimecmp write: 1 = spurious interrupt taken
#  bits 9-15  sret with SPIE=1   k = 0,1,2,3,4,6,8 nops after the write (the handler's return path)
#  bit 16     wfi right after the write (SIE=0, STIE=1): 1 = woke at once (time delta < 2000)
#  bit 17     wfi 200 nops after the write: 1 = woke at once (expect 0; the control for bit 16)
#  bit 18     wfi with STIP stale and no write: 1 = woke at once (expect 1; wfi's positive control)
#  bit 19     error: STIP never read 1 after stimecmp = 0
# Registers: gp/x3 result; s2/x18 the S interrupt count; s4/x20 the bit accumulator; t5/x30 M's continuation.
#include "riscv_test.h"
#include "test_macros.h"

#define STIMECMP 0x14D
#define MENVCFG  0x30A

.option norvc
.section .text.init
.globl _start
_start:
  lla t0, m_handler
  csrw mtvec, t0
  lla t0, s_handler
  csrw stvec, t0
  csrw medeleg, x0
  li t0, 0x20
  csrw mideleg, t0
  csrw mie, x0
  csrw satp, x0
  li t0, -1
  csrw mcounteren, t0
  csrw scounteren, t0
  li t0, -1
  srli t0, t0, 10
  csrw pmpaddr0, t0
  li t0, 0x1f
  csrw pmpcfg0, t0
  li t0, 1
  slli t0, t0, 63
  csrs MENVCFG, t0             # STCE
  li s4, 0
  lla x30, m_done
  lla t0, s_main
  csrw mepc, t0
  li t0, 0x1800
  csrc mstatus, t0
  li t0, 0x800
  csrs mstatus, t0             # MPP = S
  mret
m_done:
  li gp, 0xA
  slli gp, gp, 20
  or gp, gp, s4
  RVTEST_FAIL

# ------------------------------------------------------------------ S
.macro STALE                   # STIP stale-high, SIE and STIE clear, count 0
  csrci sstatus, 2
  li t0, 0x20
  csrc sie, t0
  csrw STIMECMP, x0
  li t2, 10000
91:
  csrr t1, sip
  andi t1, t1, 0x20
  bnez t1, 92f
  addi t2, t2, -1
  bnez t2, 91b
  li t1, 1
  slli t1, t1, 19
  or s4, s4, t1
92:
  li s2, 0
  csrr t6, time
  li t1, 1
  slli t1, t1, 40
  add t6, t6, t1               # t6 = far future
.endm
.macro SPIN n
  .rept \n
  nop
  .endr
.endm
.macro RECORD bit              # s2 != 0 -> set the bit; close SIE and STIE
  csrci sstatus, 2
  li t0, 0x20
  csrc sie, t0
  beqz s2, 93f
  li t1, 1
  slli t1, t1, \bit
  or s4, s4, t1
93:
.endm
.macro ARM_CSRSI k, bit
  STALE
  li t0, 0x20
  csrs sie, t0                 # Linux: csr_set(CSR_IE, IE_TIE) first
  csrw STIMECMP, t6            # then the far-future compare
  SPIN \k
  csrsi sstatus, 2             # open
  SPIN 32
  RECORD \bit
.endm
.macro ARM_SRET k, bit
  STALE
  lla t0, 94f
  csrw sepc, t0
  li t0, 0x120                 # SPP = S, SPIE = 1
  csrs sstatus, t0
  li t0, 0x20
  csrs sie, t0
  csrw STIMECMP, t6
  SPIN \k
  sret
94:
  SPIN 32
  RECORD \bit
.endm
.macro ARM_WFI pre, write, bit # pre nops; write: 1 = one stimecmp write of C = time + 1000 ticks (sim: 1 tick per 4 cycles)
  STALE
  li t0, 0x20
  csrs sie, t0
  csrr t3, time
  .if \write
  addi a1, t3, 1000            # C: a real compare, so a non-spurious wfi still returns (at C)
  csrw STIMECMP, a1
  .else
  addi a1, t3, 1000            # no write: STIP stays stale-high; "early" = before t3 + 1000
  .endif
  SPIN \pre
  wfi
  csrr t4, time
  bgeu t4, a1, 95f             # woke at or after C: not early
  li t1, 1
  slli t1, t1, \bit
  or s4, s4, t1
95:
  li t0, 0x20
  csrc sie, t0
.endm

.align 4
s_main:
  # bit 0: positive control
  STALE
  csrsi sstatus, 2
  li t0, 0x20
  csrs sie, t0
  SPIN 32
  RECORD 0
  # bit 1: negative control
  STALE
  li t0, 0x20
  csrs sie, t0
  csrw STIMECMP, t6
  SPIN 200
  csrsi sstatus, 2
  SPIN 32
  RECORD 1
  ARM_CSRSI 0, 2
  ARM_CSRSI 1, 3
  ARM_CSRSI 2, 4
  ARM_CSRSI 3, 5
  ARM_CSRSI 4, 6
  ARM_CSRSI 6, 7
  ARM_CSRSI 8, 8
  ARM_SRET 0, 9
  ARM_SRET 1, 10
  ARM_SRET 2, 11
  ARM_SRET 3, 12
  ARM_SRET 4, 13
  ARM_SRET 6, 14
  ARM_SRET 8, 15
  ARM_WFI 0, 1, 16
  ARM_WFI 200, 1, 17
  ARM_WFI 0, 0, 18
  li t0, -1
  csrw STIMECMP, t0
  ecall

.align 4
s_handler:
  addi s2, s2, 1
  li t0, 0x20
  csrc sie, t0                 # Linux: csr_clear(CSR_IE, IE_TIE)
  sret

.align 4
m_handler:
  csrr t0, mcause
  li t1, 9
  beq t0, t1, 7f
  li gp, 0xEE                  # anything else in M is an error: report mcause
  slli gp, gp, 20
  or gp, gp, t0
  RVTEST_FAIL
7:                             # not 1: -- RVTEST_FAIL's own local label is 1:
  jr x30

RVTEST_CODE_END
  .data
RVTEST_DATA_BEGIN
RVTEST_DATA_END
