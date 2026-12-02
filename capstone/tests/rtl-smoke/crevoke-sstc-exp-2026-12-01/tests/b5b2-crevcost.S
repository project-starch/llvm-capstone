# See LICENSE for license details.
# Instruction names are lower case in comments because this file goes through cpp (a macro name followed by a parenthesis is a call).
#*****************************************************************************
# b5b2-crevcost.S -- the cost of CREVOKE on Line B's final core (b42c8c644): a run of CC_N + 1 records (o and a fan of
# CC_N children), contiguous or scattered over record pages, timed with and without an M timer (2026-11-28)
#-----------------------------------------------------------------------------
#
# llvm-capstone docs/plans/2026-11-28-line-b-completion.md item 2.6 (revocation cost on silicon). The paper's P1 rows
# (ebc1700a macros/results.tex :352-372: 32 / 39 cycles per node contiguous / scattered at 100,000 and 450,000 nodes)
# came from a Linux domain on P1's paged table. Line B's CREVOKE is a forward scan to the run's end and a backward check
# and release in chunks of 64 records, interruptible after a chunk (capstone_sublet_life.sv :34-51); this test reads
# its cost in cycles per node, the record-table walks, and, under the timer, the restarts.
#
# Setup (M): a paged table at TBL (a fixed DRAM address, outside the image; every word of it written here, since DRAM
# is not zeroed), b5b2-crevint.S's first records 3..6 (CSMINT's root {0,3} keying, checked as there), NOGROW set and a
# capacity with room to spare, so no cause 30 is involved. CSMINT's root over page_a in x26/s10. S: o = cderive x25/s9
# <- x26, 2048, then CC_N children of o (a fan, each 16 bytes), so the list is o, then the children newest first.
#   default (contiguous): an empty free list; o and its children take the never-used slots 7, 8, ..., 7 + CC_N.
#   -DCC_SCAT (scattered): M writes a free list of CC_N + 1 records, f(k) = 256 + (k mod P) * 256 + (k div P), with
#     P = max(32, ceil((CC_N + 1) / 256)) record pages; the pops follow it, so consecutive records of the run lie on
#     pages P apart in the list's cyclic order, more than the 16-entry record TLB (ex_stage.sv PwTlbN) can hold.
#   -DCC_TIMER: the M timer, armed TICK mtime ticks ahead just before the site and re-armed TICK ahead by every timer
#     trap until the site is passed (TICK 125000 = 10 ms of silicon's 12.5 MHz mtime, the 100 Hz tick). The handler
#     counts the traps, those whose mepc is the site, and its own cycles (mcycle at its entry and before its mret).
# Around the site S reads mcycle and hpmcounter3..6, which M programs as: 3 = event 29 (a lifetime-table walk started,
# a record-TLB miss), 4 = event 31 (a paged-table record access), 5 = event 23 (an R-43 replay: the way a PARTIAL
# CREVOKE re-executes), 6 = event 2 (an L1D miss). Then three cderives from the root (their ids, LCC 8) and a cderive
# from the dead o (its cause). M checksums the table's pages (rotate left 1, xor each doubleword).
# Prints: crevoke's cause, its cycles, walks, record accesses, replays, L1D misses (each the difference across the
#   site), timer traps, timer traps at the site, the handler's cycles, the three ids, the dead-o cause, the checksum,
#   the M trap count.
# -DCC_CORRUPT=k (2026-12-01, the claim-auditor's failure A on the L3 build, contiguous CC_N = 200 only): before the
#   site S asks M (ecall with a7 = 1) to overwrite one child's next pointer in the table, so the run is corrupt:
#   1  the 64th member (slot 144, the last of the first chunk of 64) -> slot 150, a member of that same chunk;
#   2  the 64th member -> o (slot 7);
#   3  the 64th member -> slot 5000, never allocated;
#   4  the control: the 11th member (slot 197) -> slot 200, inside the first chunk.
#   The list is o (7), then 207, 206, ..., 8 (children newest first), so the 64th member is slot 144 and the record
#   after the first chunk is slot 143.
# Registers, both spellings: M's handler uses t0/x5, t1/x6, t2/x7, s1/x9 (the cause record), t3/x28 (the trap count),
#   t5/x30 (its continuation); S keeps nothing in t0-t2 around the site.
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
li t0, 29
csrw mhpmevent3, t0            # a lifetime-table walk started (a record-TLB miss)
li t0, 31
csrw mhpmevent4, t0            # a paged-table record access
li t0, 23
csrw mhpmevent5, t0            # an R-43 replay
li t0, 2
csrw mhpmevent6, t0            # an L1D miss
csrw mcountinhibit, x0
li s1, 0
li t0, TBL
csrw SREVROOT, t0
#ifdef CC_TIMER
li t0, 0x80
csrw mie, t0                   # MTIE: M interrupts are taken in S whatever mstatus.MIE says
#endif
li t0, 0x1800
csrc mstatus, t0
li t0, 0x800
csrs mstatus, t0               # MPP = S
lla t0, s_part
csrw mepc, t0
lla x30, m_after
mret

m_after:
li t1, TBL                     # the checksum: the header, directory and record pages
li t2, CC_NP
slli t2, t2, 12
li a0, TBL_RP
add t2, t2, a0
li a0, 0
1:
ld a1, 0(t1)
slli a2, a0, 1
srli a0, a0, 63
or a0, a0, a2
xor a0, a0, a1
addi t1, t1, 8
bltu t1, t2, 1b
lla t1, results
.irp k, 0,1,2,3,4,5,6,7,8,9,10,11,12
ld t2, 8 * \k(t1)
CAPPRINT(t2)
.endr
CAPPRINT(a0)
CAPPRINT(x28)
csrw SREVROOT, x0
RVTEST_PASS

# ---------------------------------------------------------------- S
.align 4
s_part:
  li a1, 2048
  CDERIVE(x25, x26, a1)        # o
  li a1, 16
  li a4, CC_N
1:
  CDERIVE(x24, x25, a1)        # a child of o: directly after o in the list
  addi a4, a4, -1
  bnez a4, 1b
  li x23, 0
  li s1, 0
#ifdef CC_CORRUPT
  li a7, 1
  ecall                        # M overwrites one next pointer (CC_X_SLOT -> CC_X_NEXT)
#endif
#ifdef CC_TIMER
  li a2, MTIME
  ld a3, 0(a2)
  li a2, TICK
  add a3, a3, a2
  li a2, MTIMECMP
  sd a3, 0(a2)
#endif
  csrr s2, hpmcounter3
  csrr s3, hpmcounter4
  csrr s4, hpmcounter5
  csrr s5, hpmcounter6
  rdcycle a0
site:
  CREVOKE(x25, x0)
  rdcycle a1
  csrr s6, hpmcounter3
  csrr s7, hpmcounter4
  csrr a2, hpmcounter5
  csrr a3, hpmcounter6
  mv a5, s1                    # crevoke's cause
  sub a6, a1, a0
  lla a4, results
  sd a5, 0(a4)
  sd a6, 8(a4)
  sub s6, s6, s2
  sd s6, 16(a4)
  sub s7, s7, s3
  sd s7, 24(a4)
  sub a2, a2, s4
  sd a2, 32(a4)
  sub a3, a3, s5
  sd a3, 40(a4)
  li a2, -1
  li a3, MTIMECMP
  sd a2, 0(a3)                 # no more timer
  lla a3, ints_total
  ld a2, 0(a3)
  sd a2, 48(a4)
  lla a3, ints_site
  ld a2, 0(a3)
  sd a2, 56(a4)
  lla a3, h_cycles
  ld a2, 0(a3)
  sd a2, 64(a4)
  li a1, 16
  CDERIVE(x20, x26, a1)
  CDERIVE(x21, x26, a1)
  CDERIVE(x22, x26, a1)
  li a2, 0; LCC(a2, x20, x8); sd a2, 72(a4)
  li a2, 0; LCC(a2, x21, x8); sd a2, 80(a4)
  li a2, 0; LCC(a2, x22, x8); sd a2, 88(a4)
  li s1, 0
  CDERIVE(x24, x25, a1)        # from the dead o
  sd s1, 96(a4)
  li a7, 0
  ecall

# ---------------------------------------------------------------- M
.align 4
trap_handler:
  csrr t0, mcause
  bltz t0, m_irq
  li t1, 9
  bne t0, t1, 2f
#ifdef CC_CORRUPT
  bnez a7, m_corrupt
#endif
  jr x30                       # S's ecall: M's continuation
2:
  mv s1, t0
  addi x28, x28, 1
  csrr t1, mepc
  addi t1, t1, 4
  csrw mepc, t1
  mret
#ifdef CC_CORRUPT
m_corrupt:                     # next = w0[63:34] (next[29:0]); w1[0] = next[30] stays 0 for these slots
  li a7, 0
  li t1, TBL_RP + 16 * CC_X_SLOT
  ld t2, 0(t1)
  slli t2, t2, 30
  srli t2, t2, 30              # keep depth and the low bits, w0[33:0]
  li t0, CC_X_NEXT
  slli t0, t0, 34
  or t2, t2, t0
  sd t2, 0(t1)
  csrr t1, mepc
  addi t1, t1, 4
  csrw mepc, t1
  mret
#endif
m_irq:
  csrr t2, mcycle              # the handler's own cycles, from here to its mret
  lla t1, ints_total
  ld t0, 0(t1)
  addi t0, t0, 1
  sd t0, 0(t1)
  csrr t0, mepc
  lla t1, site
  bne t0, t1, 3f
  lla t1, ints_site
  ld t0, 0(t1)
  addi t0, t0, 1
  sd t0, 0(t1)
3:
  li t1, MTIME
  ld t0, 0(t1)
  li t1, TICK
  add t0, t0, t1
  li t1, MTIMECMP
  sd t0, 0(t1)                 # the next tick (the site disarms the timer after the CREVOKE)
  lla t1, h_cycles
  ld t0, 0(t1)
  sub t0, t0, t2
  csrr t2, mcycle
  add t0, t0, t2
  sd t0, 0(t1)
  mret

.align 12
img_end:
RVTEST_CODE_END

  .data
RVTEST_DATA_BEGIN
.balign 16
results: .zero 128
ints_total: .dword 0
ints_site: .dword 0
h_cycles: .dword 0
.align 12
page_a:
  .zero 4096
page_a_end:
RVTEST_DATA_END
