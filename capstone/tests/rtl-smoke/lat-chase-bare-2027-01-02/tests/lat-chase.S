# See LICENSE for license details.
# Instruction names are lower case in comments because this file goes through cpp (a macro name followed by a
# parenthesis is a call).
#*****************************************************************************
# lat-chase.S -- the D$ miss latency on today's seals, per arm (rtl lane, 2027-01-02)
#-----------------------------------------------------------------------------
#
# Why: the only silicon miss latency on record (E4, 1bfff7776 2026-09-10, and its R-43 v2 repeat) predates the page
# bitmap, so each of its misses also took a tag read; Plain's miss latency was never measured. The L2 and D$-side levers
# are priced from this number, so it is measured on Full e4040462f and Plain 02aef4d75 with one loop.
#
# A dependent-load chase over a region of S bytes: one pointer per 64-byte line (offset 0), the lines linked in ONE
# random cycle (Sattolo's shuffle, fixed LCG seed), for S = 4 KiB, 16 KiB, 32 KiB, 64 KiB, 128 KiB, 256 KiB, 1 MiB, 4 MiB.
# The region starts at the first 4 KiB boundary past _end (not in the image, never zeroed by the prologue: the build
# writes every line it reads). Per size: build the cycle, one warm traversal of min(N, 16384) loads, then NPASS timed
# passes of PASS_LOADS loads, each bracketed by mcycle, minstret
# (No L1D invalidation between sizes: the warm pass is enough. A first version blamed its flat 8.0 / 12.0 cycles per load
# from 16 KiB on a CSR 0x7C1 toggle; that was wrong -- the recorder's base register was x9 = s1, the region base, which
# CAPPRINT zeroes, so every size after the first chased address 0. The recorder base is now x19, which this file never
# names, and every pass checks its chain pointer, below.)
# and mhpmcounter3-5 = events 2 (L1D miss), 24 (tag read issued), 25 (marked-page load freed by the TWC). Plain has no
# events 24/25 (its case has no such entries): they read 0 there. Plain RV64 in M, bare translation, no custom opcode
# in the plain build.
#
# The marked build (Full only): before the sizes, a capability (CSMINT descriptor, as tag-expose's bare kit) is stored at offset 48
# of every page of the 4 MiB region, which marks every page; the chase itself stays plain ld at offset 0 (the tag path
# is address-based). Phase 0 runs the sizes with the TWC on (2^14 words = 2 MiB of reach on e4040462f); then one plain
# store into the tag region turns the TWC off until reset (wt_axi_adapter: a software write into the tag region), and
# phase 1 runs the sizes again, so every marked miss issues its tag read.
#
# Prints, per phase, per size, per pass: cycles, instret, ev2, ev24, ev25 (5 values); then the trap count (0) and the
# chain-guard count (0): after every pass s1 must still equal the region base saved in memory at the start, and the chain
# pointer must lie in [base, base + 64 N); else the pass chased something other than the region and its reading is void.
# (Checking a0 against s1 alone is blind to the original bug: s1 and the chain both became 0, and 0 is in [0, 64 N).)
# Cycles per dependent load = cycles / PASS_LOADS; the loop is 3 instructions per load (norvc).
#include "riscv_test.h"
#include "test_macros.h"
#include "asm_insn.h"

#ifndef MARK
#define MARK 0
#endif
#ifndef PASS_LOADS
#define PASS_LOADS 16384
#endif
#ifndef NPASS
#define NPASS 3
#endif
#define REGION_PAGES 1024                  /* 4 MiB, the largest size */

#if MARK
/* CSMINT of a NONLIN capability over [x(LO), x(HI)) from a descriptor {base, end, perms 0x10f, cursor = base, 0, 0}, then
   an M ldc of it (tag-expose.S's CS_MINT_INTO, with the bounds in registers). Clobbers a0, a5. */
#define CS_MINT_REGS(REG, LO, HI) \
  lla a0, mint_desc; sd LO, 0(a0); sd HI, 8(a0); li a5, 0x10f; sd a5, 16(a0); \
  sd LO, 24(a0); sd x0, 32(a0); sd x0, 40(a0); addi a5, a0, 48; .insn r 0x5B, 0x1, 0x50, a3, a5, a0; LDC(REG, a5, 0)
#endif

#define SNAP csrr s4, mcycle; csrr s5, minstret; csrr s6, 0xB03; csrr s7, 0xB04; csrr s8, 0xB05
#define ENDP csrr t2, mcycle; csrr t3, minstret; csrr t4, 0xB03; csrr t5, 0xB04; csrr t6, 0xB05; \
             sub t2, t2, s4; CAPPRINT(t2); sub t3, t3, s5; CAPPRINT(t3); sub t4, t4, s6; CAPPRINT(t4); \
             sub t5, t5, s7; CAPPRINT(t5); sub t6, t6, s8; CAPPRINT(t6)

.option norvc

.section .text.init
.globl _start
_start:
  li   gp, 1
  csrwi mie, 0
  la   t0, trap_handler
  csrw mtvec, t0
  li   s11, 0                        # trap count
  li   tp, 0                         # chain-guard count
  li   t0, 2
  csrw 0x323, t0                     # mhpmevent3 = L1D misses
  li   t0, 24
  csrw 0x324, t0                     # mhpmevent4 = tag read issued (Full)
  li   t0, 25
  csrw 0x325, t0                     # mhpmevent5 = marked-page load freed by the TWC (Full)

  lla  s1, _end                      # s1 = the region: the first 4 KiB boundary past _end
  li   t0, 4095
  add  s1, s1, t0
  li   t0, -4096
  and  s1, s1, t0
  lla  t0, region_base               # the guard's reference, in memory, out of reach of any register clobber
  sd   s1, 0(t0)
  li   s0, 0                         # phase

#if MARK
  li   t0, REGION_PAGES * 4096
  add  a2, s1, t0
  mv   a1, s1
  CS_MINT_REGS(s2, a1, a2)
  li   t0, 48
  CINCOFFSET(a6, s2, t0)
  li   t1, 4096
  li   t2, REGION_PAGES
1:
  STC(a6, s2, 0)
  CINCOFFSET(a6, a6, t1)
  addi t2, t2, -1
  bnez t2, 1b
  fence
#endif

phase:
  lla  s9, sizes
size_loop:
  ld   a2, 0(s9)                     # N lines (0 ends the table)
  beqz a2, phase_end
  mv   a1, s1
  jal  ra, build
  li   t1, 16384                     # warm: min(N, 16384) loads
  bgeu a2, t1, 2f
  mv   t1, a2
2:
  ld   a0, 0(a0)
  addi t1, t1, -1
  bnez t1, 2b
  li   s10, NPASS
pass:
  li   t1, PASS_LOADS
  SNAP
3:
  ld   a0, 0(a0)
  addi t1, t1, -1
  bnez t1, 3b
  ENDP
  lla  t0, region_base               # chain guard: s1 == base, base <= a0 < base + 64 N
  ld   t1, 0(t0)
  bne  s1, t1, 8f
  slli t0, a2, 6
  add  t0, t0, t1
  bltu a0, t1, 8f
  bltu a0, t0, 9f
8:
  addi tp, tp, 1
9:
  addi s10, s10, -1
  bnez s10, pass
  addi s9, s9, 8
  j    size_loop

phase_end:
#if MARK
  bnez s0, done
  li   s0, 1
  # one plain byte store into the tag region turns the TWC off until reset: the tag byte of the region's first granule
  # (no capability there; it reads 0 and 0 is written). tag byte = CAP_TAG_MEM_BASE + ((paddr - 0x8000_0000) >> 4)
  li   t0, 0x80000000
  sub  t0, s1, t0
  srli t0, t0, 4
  li   t1, 0xBC2D2D2D
  add  t0, t0, t1
  sb   x0, 0(t0)
  fence
  j    phase
done:
#endif
  CAPPRINT(s11)
  CAPPRINT(tp)
  RVTEST_PASS                        # on the board: CAP_PASS, the UART report (inc/asm_insn.h)

# build(a1 = region, a2 = N lines) -> a0 = region: line i's word 0 holds the address of its successor in one random
# cycle over the N lines (Sattolo). Clobbers t0-t6, a3-a5.
build:
  li   t0, 0
  mv   t1, a1
4:
  sd   t0, 0(t1)
  addi t0, t0, 1
  addi t1, t1, 64
  bltu t0, a2, 4b
  li   a3, 0x2545F4914F6CDD1D        # fixed seed: the same cycle on every seal
  li   a4, 6364136223846793005
  li   a5, 1442695040888963407
  addi t0, a2, -1
5:
  beqz t0, 6f
  mul  a3, a3, a4
  add  a3, a3, a5
  srli t2, a3, 33
  remu t2, t2, t0                    # j in [0, i)
  slli t3, t0, 6
  add  t3, t3, a1
  slli t4, t2, 6
  add  t4, t4, a1
  ld   t5, 0(t3)
  ld   t6, 0(t4)
  sd   t6, 0(t3)
  sd   t5, 0(t4)
  addi t0, t0, -1
  j    5b
6:
  li   t0, 0
  mv   t1, a1
7:
  ld   t2, 0(t1)
  slli t2, t2, 6
  add  t2, t2, a1
  sd   t2, 0(t1)
  addi t0, t0, 1
  addi t1, t1, 64
  bltu t0, a2, 7b
  mv   a0, a1
  ret

.align 2
trap_handler:
  addi s11, s11, 1
  csrr t0, mepc
  addi t0, t0, 4
  csrw mepc, t0
  mret

.align 4
_end_of_text:

RVTEST_CODE_END

  .data
RVTEST_DATA_BEGIN
  TEST_DATA
.align 3
sizes:
  .dword 64, 256, 512, 1024, 2048, 4096, 16384, 65536, 0
region_base:
  .dword 0
#if MARK
.align 4
mint_desc:
  .zero 64
#endif
RVTEST_DATA_END
