# See LICENSE for license details.
# Instruction names are lower case in comments because this file goes through cpp (a macro name followed by a parenthesis is a call).
#*****************************************************************************
# b5b2-crevwin.S -- the window between a PARTIAL CREVOKE's stop and its restart, for the L3 build's prefix-first
# release (the semantics owner's condition, 2026-12-01)
#-----------------------------------------------------------------------------
#
# L3 (capstone_sublet_life.sv SL_FWD1) releases each chunk from the run's front, so at a PARTIAL stop a live record can
# sit under a released ancestor, a state the reference (release from the end) never produces. The semantics owner
# accepted that for an experiment bitstream on one condition: lifetime operations run in the window, and after the
# restart no record derived from o is live and every record outside o's subtree is as before.
# The table setup is b5b2-crevcost.S's (paged, records 3..6, CSMINT's root {0,3} in x26/s10, contiguous, capacity for
# CC_N = 200). S builds: Z = a child of the root, Z2 = Z's child, then o = a child of the root (so the list is root, o,
# Z, Z2, 6, 5, 4), A = o's child, and CW_M = 200 children of A (a_1 ... a_200; the list is o, A, a_200, ..., a_1, Z).
# Depths: o 1, A 2, a_i 3, Z 1, Z2 2. B = a_(CW_M + 1 - CW_K): under L3 with chunks of CW_K the first record after
# the first chunk (A, a_200 ... ), still live at the stop under a released A.
# The site is CREVOKE(o). M arms the timer CW_TICK mtime ticks ahead just before it (each trap that finds no PARTIAL
# re-arms with a delay CW_TICK longer, cw_d, so the CREVOKE gets to issue). The first timer trap at the site after a
# PARTIAL turns the timer off for good and sends S to the window, which runs the arm's operations and jumps back to the
# site: the restart runs to the end. A PARTIAL is the R-43 replay counter moved AND a release seen in the table: word 1
# of A (L3's first chunk) or of a_1 (the old path's first chunk, from the run's end) differs from M's snapshot at the
# arm. (b67748915 opened a window on the counter alone and re-armed the timer after it, so later PARTIALs opened more
# windows: 7-10 per arm.) M records word 1 of A, B and a_1 at the window's entry (wsnap +16/+24/+32) and of B again after
# (i) (wsnap +40, an ecall with a7 4), so the stop's position and what (i) did to B are read from the trace's stores.
# CW_ARM, a mask:
#   1  (i)   X = cderive(o), then crevoke(X)
#   2  (ii)  Y = cderive(B)
#   4  (iii) W = cderive(A), A being the run's first member (released under L3, live under the old path)
#   0  the control: a stop and a restart with nothing in between.
# Then M walks the root's list from slot 3 (count, a rotate-xor hash of {slot, word 0, word 1}, Z's next / depth /
# generation and both of Z2's words against M's snapshot taken before the site), and S derives from every capability
# it holds: o, A, a_200, B, X, Y, W (each must be dead, 25, when it was made) and Z, Z2 (live, 0).
# Prints (20 + 1): the CREVOKE's cause, replays across it, windows entered, (i) cderive and crevoke causes, (ii) and
#   (iii) cderive causes, the list's count and hash, Z's and Z2's unchanged flags, the nine liveness causes (o, A,
#   a_200, B, X, Y, W, Z, Z2), the M trap count.
# Registers, both spellings: S keeps o x25/s9, A x23/s7, a_200 x24/s8, B x19/s3, X x20/s4, Y x21/s5, W x22/s6,
#   Z x18/s2, Z2 x27/s11, the derive destination x31/t6, the cause record s1/x9 (M writes it), a7/x17 the ecall
#   selector (2 arm, 3 walk, 0 end); M uses t0-t2/x5-x7, a0-a3/x10-x13, a5/x15, a6/x16 (S holds nothing there across
#   an ecall or the window), x28/t3 its trap count, x30/t5 its continuation. The replay count before the site is in
#   memory (rep0), not a register.
#define CC_N 200
#define CW_M 200
#ifndef CW_K
#define CW_K 16
#endif
#ifndef CW_TICK
#define CW_TICK 16
#endif
#ifndef CW_ARM
#define CW_ARM 0
#endif
#include "riscv_test.h"
#include "test_macros.h"
#include "asm_insn.h"

#define SREVROOT 0x5C1
#define MTIME    0x200bff8
#define MTIMECMP 0x2004000
#ifndef CC_N
#define CC_N 1000
#endif
#ifdef CC_CORRUPT
#if CC_N != 200
#error CC_CORRUPT needs CC_N 200
#endif
#ifdef CC_SCAT
#error CC_CORRUPT is contiguous only
#endif
#if CC_CORRUPT == 1
#define CC_X_SLOT 144
#define CC_X_NEXT 150
#elif CC_CORRUPT == 2
#define CC_X_SLOT 144
#define CC_X_NEXT 7
#elif CC_CORRUPT == 3
#define CC_X_SLOT 144
#define CC_X_NEXT 5000
#elif CC_CORRUPT == 4
#define CC_X_SLOT 197
#define CC_X_NEXT 200
#else
#error CC_CORRUPT is 1 to 4
#endif
#endif
#ifndef TICK
#define TICK 125000
#endif
#define TBL      0x81000000
#define TBL_D1   (TBL + 0x1000)
#define TBL_D2   (TBL + 0x2000)
#define TBL_RP   (TBL + 0x10000)
/* rd = word 1 of the record whose id is in idreg (idreg is clobbered; t0 is the scratch) */
#define REC_W1(rd, idreg) li t0, 0x1ffffff; and idreg, idreg, t0; slli idreg, idreg, 4; li t0, TBL_RP; add idreg, idreg, t0; ld rd, 8(idreg)
#ifdef CC_SCAT
#define CC_P0    ((CC_N + 1 + 255) / 256)
#if (CC_N + 1 + 255) / 256 < 32
#define CC_P     32
#else
#define CC_P     CC_P0
#endif
#define CC_NEXT  (256 + CC_P * 256)
#define CC_CAP   (CC_NEXT + 512)
#else
#define CC_NEXT  7
#define CC_CAP   (((CC_N + 8 + 512 + 255) / 256) * 256)
#endif
#define CC_NP    (CC_CAP / 256)
#define CC_ND2   ((CC_NP + 511) / 512)

#define CS_MINT_INTO(REG, LO, HI) \
  .pushsection .data; .balign 16; 77: .zero 64; .popsection; \
  lla a0, 77b; lla a3, LO; sd a3, 0(a0); lla a4, HI; sd a4, 8(a0); li a5, 0x10f; sd a5, 16(a0); \
  sd a3, 24(a0); sd x0, 32(a0); sd x0, 40(a0); addi a5, a0, 48; .insn r 0x5B, 0x1, 0x50, a3, a5, a0; LDC(REG, a5, 0)

.option norvc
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
csrw mcounteren, t0
csrw scounteren, t0
li t0, -1
srli t0, t0, 10
csrw pmpaddr0, t0
li t0, 0x1f
csrw pmpcfg0, t0
li t0, -1
li t1, MTIMECMP
sd t0, 0(t1)                   # no timer until the site arms it

# ---------------------------------------------------------------- the table, every word written
li t1, TBL                     # the header and directory pages: zero
li t2, TBL_RP
1:
sd x0, 0(t1)
addi t1, t1, 8
bltu t1, t2, 1b
li t0, 0xffffffff00000000      # every record's word 1 retired, word 0 zero (the page-initialisation rule)
li t1, TBL_RP
li t2, CC_NP
slli t2, t2, 12
add t2, t2, t1
2:
sd x0, 0(t1)
sd t0, 8(t1)
addi t1, t1, 16
bltu t1, t2, 2b
li s8, TBL                     # the header
li t0, 3
slli t0, t0, 62
li t1, CC_CAP
or t0, t0, t1
sd t0, 0(s8)                   # RECYCLE | PAGED | capacity
li t0, CC_NEXT
sd t0, 8(s8)                   # next
#ifdef CC_SCAT
li t0, CC_N + 1
slli t0, t0, 32
ori t0, t0, 256                # f(0) = 256
sd t0, 16(s8)                  # {count, head}
#else
sd x0, 16(s8)                  # an empty free list
#endif
li t0, 4
sd t0, 24(s8)                  # allocations so far
li t0, 0x32454741
slli t0, t0, 32
li t1, 0x50444f4e
or t0, t0, t1
sd t0, 32(s8)                  # magic NODPAGE2
sd x0, 40(s8)                  # retired 0
li t0, 1
sd t0, 48(s8)                  # NOGROW
sd x0, 56(s8)
li t0, TBL_D1
sd t0, 64(s8)                  # root entry 0 -> directory 1
li t1, TBL_D1                  # directory 1 [j] -> directory 2 page j
li t0, TBL_D2
li t2, CC_ND2
3:
sd t0, 0(t1)
addi t1, t1, 8
li a0, 4096
add t0, t0, a0
addi t2, t2, -1
bnez t2, 3b
li t1, TBL_D2                  # directory 2 entry p (page j at TBL_D2 + 4096 j, entry p mod 512) -> record page p
li t0, TBL_RP
li t2, CC_NP
4:
sd t0, 0(t1)
addi t1, t1, 8
li a0, 4096
add t0, t0, a0
addi t2, t2, -1
bnez t2, 4b
li t1, TBL_RP                  # b5b2-crevint.S's records 3..6: 3 -> 6 -> 5 -> 4, the root {0,3} first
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
#ifdef CC_SCAT
# the free list: record f(k) holds next = f(k+1) (0 for the last), depth 0, prev 0, generation 0
li a0, 0                       # k
li a3, CC_P
li a4, CC_N + 1
5:
divu a1, a0, a3
remu a2, a0, a3
slli a2, a2, 8
add a2, a2, a1
addi a2, a2, 256               # f(k)
addi a5, a0, 1
li a6, 0
bgeu a5, a4, 6f
divu a1, a5, a3
remu a6, a5, a3
slli a6, a6, 8
add a6, a6, a1
addi a6, a6, 256               # f(k+1)
6:
slli a7, a2, 4
li t1, TBL_RP
add a7, a7, t1                 # the record's address
slli a6, a6, 34
sd a6, 0(a7)
sd x0, 8(a7)
addi a0, a0, 1
bltu a0, a4, 5b
#endif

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
li t0, 23
csrw mhpmevent5, t0            # an R-43 replay: how a PARTIAL CREVOKE re-executes
csrw mcountinhibit, x0
li s1, 0
li t0, TBL
csrw SREVROOT, t0
li t0, 0x80
csrw mie, t0                   # MTIE: M interrupts are taken in S whatever mstatus.MIE says
li t0, 0x1800
csrc mstatus, t0
li t0, 0x800
csrs mstatus, t0               # MPP = S
lla t0, s_part
csrw mepc, t0
lla x30, m_after
mret

m_after:
lla t1, results
.irp k, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19
ld t2, 8 * \k(t1)
CAPPRINT(t2)
.endr
CAPPRINT(x28)
csrw SREVROOT, x0
RVTEST_PASS

# ---------------------------------------------------------------- S
.align 4
s_part:
  li x20, 0                    # X, Y, W stay untagged unless the window makes them
  li x21, 0
  li x22, 0
  li x19, 0
  li a1, 16
  CDERIVE(x18, x26, a1)        # Z: the root's child; o's run will end at it
  CDERIVE(x27, x18, a1)        # Z2: Z's child
  li a1, 2048
  CDERIVE(x25, x26, a1)        # o: the list is root, o, Z, Z2, 6, 5, 4
  li a1, 1024
  CDERIVE(x23, x25, a1)        # A: o's child
  li a1, 16
  li a4, CW_M
1:
  CDERIVE(x24, x23, a1)        # a_i (i = CW_M + 1 - a4): A's child, directly after A
  li a6, CW_M
  bne a4, a6, 3f
  lla a6, wids
  li a2, 0
  LCC(a2, x24, x8)
  sd a2, 16(a6)                # a_1's id, for M
3:
  li a6, CW_K
  bne a4, a6, 2f
  MOVC(x19, x24)               # B = a_(CW_M + 1 - CW_K): the first record after an L3 first chunk of CW_K
2:
  addi a4, a4, -1
  bnez a4, 1b                  # x24 ends as a_CW_M, the run's second member
  lla a4, zids
  li a2, 0
  LCC(a2, x18, x8)
  sd a2, 0(a4)
  li a2, 0
  LCC(a2, x27, x8)
  sd a2, 8(a4)
  lla a4, wids
  li a2, 0
  LCC(a2, x23, x8)
  sd a2, 0(a4)                 # A's id
  li a2, 0
  LCC(a2, x19, x8)
  sd a2, 8(a4)                 # B's id
  li s1, 0
  csrr a2, hpmcounter5
  lla a3, rep0
  sd a2, 0(a3)                 # replays before the site, for M's check
  li a7, 2
  ecall                        # M snapshots Z and Z2 and arms the timer CW_TICK ahead
site:
  CREVOKE(x25, x0)             # stopped after its first chunk; the window runs; this re-executes to the end
  csrr a2, hpmcounter5
  lla a3, rep0
  ld a3, 0(a3)
  sub a2, a2, a3
  lla a4, results
  sd s1, 0(a4)                 # the CREVOKE's cause
  sd a2, 8(a4)                 # replays
  li a7, 3
  ecall                        # M walks the root's list and compares Z and Z2
  lla a4, results
  li a1, 16
  li s1, 0
  CDERIVE(x31, x25, a1)
  sd s1, 88(a4)                # o
  li s1, 0
  CDERIVE(x31, x23, a1)
  sd s1, 96(a4)                # A
  li s1, 0
  CDERIVE(x31, x24, a1)
  sd s1, 104(a4)               # a_CW_M
  li s1, 0
  CDERIVE(x31, x19, a1)
  sd s1, 112(a4)               # B
  li s1, 0
  CDERIVE(x31, x20, a1)
  sd s1, 120(a4)               # X
  li s1, 0
  CDERIVE(x31, x21, a1)
  sd s1, 128(a4)               # Y
  li s1, 0
  CDERIVE(x31, x22, a1)
  sd s1, 136(a4)               # W
  li s1, 0
  CDERIVE(x31, x18, a1)
  sd s1, 144(a4)               # Z
  li s1, 0
  CDERIVE(x31, x27, a1)
  sd s1, 152(a4)               # Z2
  li a7, 0
  ecall

# the window: S, between the stop and the restart (M sends the stopped CREVOKE's epc here once)
.align 4
window:
  lla a4, results
  li a1, 16
#if CW_ARM & 1
  li s1, 0
  CDERIVE(x20, x25, a1)        # (i) X from o
  sd s1, 24(a4)
  li s1, 0
  CREVOKE(x20, x0)             #     and X revoked
  sd s1, 32(a4)
  li a7, 4
  ecall                        #     M records B's word 1 after (i)
#endif
#if CW_ARM & 2
  li s1, 0
  CDERIVE(x21, x19, a1)        # (ii) Y from B
  sd s1, 40(a4)
#endif
#if CW_ARM & 4
  li s1, 0
  CDERIVE(x22, x23, a1)        # (iii) W from A, the run's first member
  sd s1, 48(a4)
#endif
  li s1, 0
  j site

# ---------------------------------------------------------------- M
.align 4
trap_handler:
  csrr t0, mcause
  bltz t0, m_irq
  li t1, 9
  bne t0, t1, 2f
  li t1, 2
  beq a7, t1, m_arm
  li t1, 3
  beq a7, t1, m_walk
  li t1, 4
  beq a7, t1, m_peek
  jr x30                       # S's final ecall: M's continuation
2:
  mv s1, t0
  addi x28, x28, 1
  csrr t1, mepc
  addi t1, t1, 4
  csrw mepc, t1
  mret
m_arm:                         # snapshot Z's and Z2's words, arm the timer
  lla a5, zids
  lla a6, zsnap
  ld t1, 0(a5)
  li t2, 0x1ffffff
  and t1, t1, t2
  slli t1, t1, 4
  li t2, TBL_RP
  add t1, t1, t2
  ld t2, 0(t1)
  sd t2, 0(a6)
  ld t2, 8(t1)
  sd t2, 8(a6)
  ld t1, 8(a5)
  li t2, 0x1ffffff
  and t1, t1, t2
  slli t1, t1, 4
  li t2, TBL_RP
  add t1, t1, t2
  ld t2, 0(t1)
  sd t2, 16(a6)
  ld t2, 8(t1)
  sd t2, 24(a6)
  lla a5, wids
  lla a6, wsnap
  ld t1, 0(a5)
  REC_W1(t2, t1)
  sd t2, 0(a6)                 # A's word 1 before the site
  ld t1, 16(a5)
  REC_W1(t2, t1)
  sd t2, 8(a6)                 # a_1's word 1 before the site
  li t1, MTIME
  ld t2, 0(t1)
  addi t2, t2, CW_TICK
  li t1, MTIMECMP
  sd t2, 0(t1)
  j 5f
m_peek:                        # B's word 1 after the window's (i)
  lla a5, wids
  lla a6, wsnap
  ld t1, 8(a5)
  REC_W1(t2, t1)
  sd t2, 40(a6)
  j 5f
m_walk:                        # the root's list from slot 3: count, hash, and Z / Z2 against the snapshot
  lla a6, results
  li t1, 1
  sd t1, 72(a6)                # Z flag: 1 = unchanged (next, depth, generation)
  sd t1, 80(a6)                # Z2 flag: 1 = unchanged (both words)
  li a0, 3                     # slot
  li t1, 0                     # count
  li t2, 0                     # hash
6:
  slli a5, a0, 4
  li t0, TBL_RP
  add a5, a5, t0
  ld a1, 0(a5)
  ld a2, 8(a5)
  slli t0, t2, 1
  srli t2, t2, 63
  or t2, t2, t0
  xor t2, t2, a0
  slli t0, t2, 1
  srli t2, t2, 63
  or t2, t2, t0
  xor t2, t2, a1
  slli t0, t2, 1
  srli t2, t2, 63
  or t2, t2, t0
  xor t2, t2, a2
  addi t1, t1, 1
  lla a5, zids
  ld a3, 0(a5)
  li t0, 0x1ffffff
  and a3, a3, t0
  bne a3, a0, 7f
  lla a5, zsnap
  ld a3, 0(a5)
  beq a3, a1, 71f
  sd x0, 72(a6)
71:
  ld a3, 8(a5)
  srli a3, a3, 32
  srli t0, a2, 32
  beq a3, t0, 7f
  sd x0, 72(a6)
7:
  lla a5, zids
  ld a3, 8(a5)
  li t0, 0x1ffffff
  and a3, a3, t0
  bne a3, a0, 8f
  lla a5, zsnap
  ld a3, 16(a5)
  beq a3, a1, 81f
  sd x0, 80(a6)
81:
  ld a3, 24(a5)
  beq a3, a2, 8f
  sd x0, 80(a6)
8:
  srli a0, a1, 34
  andi t0, a2, 1
  slli t0, t0, 30
  or a0, a0, t0                # next
  beqz a0, 9f
  li t0, 64
  bltu t1, t0, 6b
9:
  sd t1, 56(a6)                # count
  sd t2, 64(a6)                # hash
5:
  csrr t1, mepc
  addi t1, t1, 4
  csrw mepc, t1
  mret
m_irq:
  lla t1, results
  ld t2, 16(t1)
  bnez t2, 7f                  # a window has run: the timer stays off
  csrr t0, mepc
  lla t1, site
  bne t0, t1, 4f               # taken before the site: the CREVOKE has not run
  csrr t1, mhpmcounter5
  lla t2, rep0
  ld t2, 0(t2)
  beq t1, t2, 4f               # at the site but no PARTIAL yet (taken before it issued)
  lla a5, wids
  lla a6, wsnap
  ld t1, 0(a5)
  REC_W1(t2, t1)
  ld t1, 0(a6)
  bne t1, t2, 8f               # A's word 1 moved: a release (L3's first chunk)
  ld t1, 16(a5)
  REC_W1(t2, t1)
  ld t1, 8(a6)
  beq t1, t2, 4f               # neither moved: the counter moved without a release, not a PARTIAL
8:
  ld t1, 0(a5)
  REC_W1(t2, t1)
  sd t2, 16(a6)                # A's word 1 at the window's entry
  ld t1, 8(a5)
  REC_W1(t2, t1)
  sd t2, 24(a6)                # B's
  ld t1, 16(a5)
  REC_W1(t2, t1)
  sd t2, 32(a6)                # a_1's
  li t1, -1
  li t2, MTIMECMP
  sd t1, 0(t2)                 # the timer off: one window, then the restart runs to the end
  lla t1, results
  ld t2, 16(t1)
  addi t2, t2, 1
  sd t2, 16(t1)                # windows entered
  lla t1, window
  csrw mepc, t1
  mret
4:
  # Re-arm with a delay that grows by CW_TICK at every such trap. A fixed CW_TICK re-arm (e2919fccd) livelocked: MTIP
  # was pending again at every mret, so every trap was taken before the CREVOKE issued (24,873 of them in 3M cycles, the
  # replay counter never moved). The first delay that outlasts the handler and MTIP's latency lets the CREVOKE issue,
  # and MTIP rises within about one step after it; the unit stops only at a chunk boundary, so the first PARTIAL has
  # released one chunk (linear, not doubling, so the stop does not overshoot the first chunk).
  lla t1, cw_d
  ld t2, 0(t1)
  addi t0, t2, CW_TICK
  sd t0, 0(t1)
  li t1, MTIME
  ld t0, 0(t1)
  add t2, t2, t0
  li t1, MTIMECMP
  sd t2, 0(t1)
  mret
7:
  li t1, -1
  li t2, MTIMECMP
  sd t1, 0(t2)
  mret

.align 12
img_end:
RVTEST_CODE_END

  .data
RVTEST_DATA_BEGIN
.balign 16
results: .zero 256
zids: .zero 16
rep0: .zero 8
cw_d: .dword CW_TICK
wids: .zero 24
wsnap: .zero 48
zsnap: .zero 32
.align 12
page_a:
  .zero 4096
page_a_end:
RVTEST_DATA_END
