# See LICENSE for license details.
#*****************************************************************************
# sstc-board.S -- the board form of sstc.S (capstone-ariane crevoke-sstc-exp eb0eed044 verif/tests/custom/capstone/sstc.S;
# changed only to include the board recorder and to record the verdict: 0x600d or 0xbad, the check number, t3).
# sstc.S -- Sstc and the time CSR (2026-12-01): stimecmp, menvcfg.STCE, STIP from (mtime >= stimecmp), and the time
# CSR read in hardware. Self-checking: each check sets TESTNUM (gp) first, and any miss ends in RVTEST_FAIL.
#-----------------------------------------------------------------------------
# M keeps every exception (medeleg 0) and delegates only the S timer interrupt (mideleg = STIP). M's handler counts
# its traps from below M in x28/t3 and records the last cause in s1; an ecall from S (cause 9) returns to M's
# continuation in x30/t5.
#  1  menvcfg.STCE (bit 63) is writable and reads back.
#  2  M reads time twice around a delay: the second read is larger (the CSR is mtime, not a trap).
#  3  S reads time: no M trap.
#  4  S arms stimecmp = time + 64 with STIE and SIE: the S timer interrupt arrives in S (scause 1<<63 | 5) within the
#     spin bound, and no M trap was taken.
#  5  STCE = 0: M sets and clears mip.STIP by hand (the control: the pre-Sstc path still works).
#  6  STCE = 1 and stimecmp = -1: M's write of mip.STIP has no effect (STIP is the compare, 0).
#  7  STCE = 0: S's access to stimecmp is illegal (M sees cause 2).
#  8  STCE = 1, mcounteren.TM = 0: S's rdtime and S's stimecmp access are both illegal (two M traps, cause 2).
#  9  (run first) OpenSBI's probe in M (runtime's sbi-keep sbi_hart.c :669-672, :695-701; this repository's
#     components/opensbi sbi_hart.c :924-940, :151-158): mcountinhibit, menvcfg and stimecmp read
#     with no trap; menvcfg written all-ones reads back exactly STCE | FIOM (bit 63 | bit 0), the implemented
#     bits, so OpenSBI's 1.12 writes (CBZE/CBCFE/PBMTE) are WARL-safe; then menvcfg cleared.
# 10  U: rdtime with mcounteren.TM = 1 and scounteren.TM = 0 is illegal; with both set it reads, no trap.
# 11  U: any access to stimecmp is illegal (its address is S-level), whatever STCE and TM say.
# 12  S: with STIE set and sstatus.SIE clear, wfi wakes when time passes stimecmp, and sip.STIP reads 1 after.
# 13  M: the time CSR agrees with the CLINT's mtime read over MMIO (0x200bff8) within 64 ticks, never behind by
#     more than 2 (the CSR is mtime registered into the core).
# Registers, both spellings: gp/x3 TESTNUM; t3/x28 the M trap count; s1/x9 the last M cause; t5/x30 M's continuation;
# s2/x18 the S interrupt flag; s3/x19 the S interrupt's scause.
#include "riscv_test.h"
#include "test_macros.h"
#include "asm_insn.h"

#define STIMECMP 0x14D
#define MENVCFG  0x30A
#define STCE_BIT 63

.option norvc
.section .text.init
.globl _start
_start:
li gp, 0
lla t0, m_handler
csrw mtvec, t0
lla t0, s_handler
csrw stvec, t0
csrw medeleg, x0
li t0, 0x20
csrw mideleg, t0               # STIP only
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
li x28, 0
li s1, 0
li s2, 0

# 9: OpenSBI's probe sequence, in M, first
li gp, 9
csrr t1, mcountinhibit
csrr t1, MENVCFG
csrr t1, STIMECMP
bnez x28, fail                 # none of the three trapped
li t0, -1
csrw MENVCFG, t0
csrr t1, MENVCFG
li t2, 1
slli t2, t2, STCE_BIT
ori t2, t2, 1
bne t1, t2, fail               # exactly STCE | FIOM
csrw MENVCFG, x0

# 1: STCE writable
li gp, 1
li t0, 1
slli t0, t0, STCE_BIT
csrs MENVCFG, t0
csrr t1, MENVCFG
srli t1, t1, STCE_BIT
beqz t1, fail

# 2: time in M advances
li gp, 2
csrr t1, time
li t2, 4000
1: addi t2, t2, -1
bnez t2, 1b
csrr t2, time
bgeu t1, t2, fail

# 3 and 4 in S
li gp, 3
lla x30, m_back1
lla t0, s_part1
csrw mepc, t0
li t0, 0x1800
csrc mstatus, t0
li t0, 0x800
csrs mstatus, t0               # MPP = S
mret
m_back1:
li gp, 4
bnez x28, fail                 # only the ecall below came to M; the handler does not count it
li t0, 1
bne s2, t0, fail
li t0, -1
srli t0, t0, 1
not t0, t0
ori t0, t0, 5                  # 1<<63 | 5
bne s3, t0, fail

# 5: STCE = 0, mip.STIP set and cleared by M
li gp, 5
li t0, 1
slli t0, t0, STCE_BIT
csrc MENVCFG, t0
li t0, 0x20
csrs mip, t0
csrr t1, mip
andi t1, t1, 0x20
beqz t1, fail
csrc mip, t0
csrr t1, mip
andi t1, t1, 0x20
bnez t1, fail

# 6: STCE = 1, stimecmp = -1: M's STIP write has no effect
li gp, 6
li t0, -1
csrw STIMECMP, t0
li t0, 1
slli t0, t0, STCE_BIT
csrs MENVCFG, t0
li t0, 0x20
csrs mip, t0
nop
nop
csrr t1, mip
andi t1, t1, 0x20
bnez t1, fail

# 7: STCE = 0: S's stimecmp access is illegal
li gp, 7
li t0, 1
slli t0, t0, STCE_BIT
csrc MENVCFG, t0
li x28, 0
lla x30, m_back2
lla t0, s_part2
csrw mepc, t0
li t0, 0x1800
csrc mstatus, t0
li t0, 0x800
csrs mstatus, t0
mret
m_back2:
li t0, 1
bne x28, t0, fail
li t0, 2
bne s1, t0, fail

# 8: STCE = 1, TM = 0: S's rdtime and stimecmp access are both illegal
li gp, 8
li t0, 1
slli t0, t0, STCE_BIT
csrs MENVCFG, t0
li t0, 2
csrc mcounteren, t0
li x28, 0
lla x30, m_back3
lla t0, s_part3
csrw mepc, t0
li t0, 0x1800
csrc mstatus, t0
li t0, 0x800
csrs mstatus, t0
mret
m_back3:
li t0, 2
bne x28, t0, fail
li t0, 2
bne s1, t0, fail

# 10, 11: U
li gp, 10
li t0, 2
csrs mcounteren, t0            # TM back on for S
csrc scounteren, t0            # but not for U
li x28, 0
lla x30, m_back4
lla t0, u_part1
csrw mepc, t0
li t0, 0x1800
csrc mstatus, t0               # MPP = U
mret
m_back4:
li t0, 1
bne x28, t0, fail              # U's first rdtime trapped
li t0, 2
csrs scounteren, t0
li x28, 0
lla x30, m_back5
lla t0, u_part2
csrw mepc, t0
li t0, 0x1800
csrc mstatus, t0
mret
m_back5:
li gp, 11
li t0, 1
bne x28, t0, fail              # 10: U's rdtime with both TM set did not trap; 11: U's stimecmp access did (one trap)
li t0, 2
bne s1, t0, fail

# 12: S wakes from wfi on the compare with SIE clear
li gp, 12
li s2, 0
lla x30, m_back6
lla t0, s_part4
csrw mepc, t0
li t0, 0x1800
csrc mstatus, t0
li t0, 0x800
csrs mstatus, t0
mret
m_back6:
li t0, 1
bne s2, t0, fail               # STIP was pending after the wfi
bnez x28, fail

# 13: the time CSR against the CLINT's mtime
li gp, 13
li t0, 0x200bff8
ld t1, 0(t0)
csrr t2, time
addi t3, t1, -2
blt t2, t3, fail               # not behind by more than 2
sub t3, t2, t1
li t4, 64
bge t3, t4, fail               # and within 64 ticks of it

# board form: the verdict goes to the recorder (the failure path of the test is a tohost store, silent on silicon)
li t0, 0x600d
CAPPRINT(t0)
CAPPRINT(gp)
CAPPRINT(t3)                   # 13: time CSR - CLINT mtime
RVTEST_PASS
fail:
li t0, 0xbad
CAPPRINT(t0)
CAPPRINT(gp)
CAPPRINT(t3)
RVTEST_PASS

# ---------------------------------------------------------------- S
.align 4
s_part1:
  csrr t1, time                # 3: no trap
  addi t1, t1, 64
  csrw STIMECMP, t1            # 4: arm
  li t0, 0x20
  csrs sie, t0
  csrsi sstatus, 2             # SIE
  li t2, 200000
1:
  bnez s2, 2f
  addi t2, t2, -1
  bnez t2, 1b
2:
  csrci sstatus, 2
  ecall
.align 4
s_part2:
  csrr t1, STIMECMP            # 7: illegal, M skips it
  ecall
.align 4
s_part3:
  csrr t1, time                # 8: illegal
  csrr t1, STIMECMP            # 8: illegal
  ecall

.align 4
s_part4:
  li x28, 0
  li t0, -1
  csrw STIMECMP, t0
  csrci sstatus, 2             # SIE clear: the interrupt stays pending, wfi still wakes
  li t0, 0x20
  csrs sie, t0
  csrr t1, time
  addi t1, t1, 64
  csrw STIMECMP, t1
  wfi
  csrr t1, sip
  andi t1, t1, 0x20
  beqz t1, 1f
  li s2, 1
1:
  li t0, -1
  csrw STIMECMP, t0
  li t0, 0x20
  csrc sie, t0
  ecall

# ---------------------------------------------------------------- U
.align 4
u_part1:
  csrr t1, time                # 10: scounteren.TM = 0: illegal
  ecall
.align 4
u_part2:
  csrr t1, time                # 10: both TM set: reads
  csrr t1, STIMECMP            # 11: illegal
  ecall

.align 4
s_handler:
  csrr s3, scause
  li t0, -1
  csrw STIMECMP, t0            # the compare drops STIP
  li s2, 1
  sret

# ---------------------------------------------------------------- M
.align 4
m_handler:
  csrr t0, mcause
  li t1, 9
  beq t0, t1, 3f
  li t1, 8
  bne t0, t1, 1f
3:
  jr x30                       # S's or U's ecall: M's continuation
1:
  mv s1, t0
  addi x28, x28, 1
  bltz t0, 2f                  # an interrupt at M was not expected: counted, no skip
  csrr t1, mepc
  addi t1, t1, 4
  csrw mepc, t1
2:
  mret

RVTEST_CODE_END

  .data
RVTEST_DATA_BEGIN
RVTEST_DATA_END
