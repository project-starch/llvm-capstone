# See LICENSE for license details.
# Instruction names are lower case in comments because this file goes through cpp (a macro name followed by a
# parenthesis is a call).
#
#*****************************************************************************
# tag-expose.S -- how many core cycles does an unfreed tag write cost at gcc's store density? (rtl lane, 2026-12-03,
# lever 1 = tag-word write coalescing in the adapter, before any design)
#-----------------------------------------------------------------------------
#
# The runtime lane's b5b2-tagpath read gcc train01 on b42c8c644 (board 1): stores 47.1 per 1,000 instructions, tag writes
# issued (ev26) 26.8/ki = 57 % of them, tag reads 4.1/ki, tag-phase cycles (ev28) 8.3 % of all cycles; its cost fit has no
# power. A coalescing buffer can only save what the core actually waits for. This test measures that wait.
# A store stream: GAP instructions per store (GAP - 1 addi filler, then one sd x0 through a capability), 2,048 stores at
# a 16-byte stride (one granule each, 8 per tag word, 256 tag words, 8 pages), in four sections of identical code that
# differ only in where the stores land:
#   U  8 unmarked pages: the page bitmap skips the tag write (the no-tag-cost control)
#   B  8 marked pages never loaded: every store misses the tag-word cache (TWC) and issues a blind tag write
#   F  8 marked pages whose 256 tag words were loaded once first (TWC-resident): a store of an unchanged byte is freed
#   M  8 marked pages, tag word i preloaded iff i mod 7 < 3 (43 % of words freed, gcc's 57/43), plus one load per
#      tag word from a fresh tag word of 8 more marked pages R (a tag read on each: ~6/ki at GAP 21, gcc 4.1/ki)
# Each marked page carries one capability (stc at its first granule) placed before any section, so the stream's store
# to that granule changes a tag byte 1 -> 0 (a real write in every arm, F included).
# HPM: mhpmcounter3..8 = events 24 (tag read), 26 (tag write), 28 (tag-phase cycles), 6 (stores), 14 (scoreboard full),
# 27 (page fill: 0 in every section, the marking is outside them). Each section prints 8 values: cycles, instret, then
# the six counters. Then the trap count (0).
#
# PRE-REGISTERED (written before any run; S12_MEM_DELAY 12, b42c8c644):
#   ev26: U 0; B 2,048; F 8 (the 8 marking granules); M 1,164 (145 unfreed words x 8 + 4 marking granules in freed
#         words). ev24: 256 in M, 0 elsewhere. ev27 0 everywhere. ev6 2,048 (+256 loads are not stores) everywhere.
#   instret equal in U, B and F (identical code); M + 256 loads + its load-cursor upkeep.
#   The quantity: stall per unfreed tag write = (cycles(B) - cycles(U)) / (ev26(B) - ev26(U)).
#     GAP 21 (gcc's density): at most 3 cycles per write (the write buffer and the adapter keep up when stores arrive
#       every ~20 instructions); F within 1 % of U.
#     GAP 5: 6-20 cycles per write (the tag phase, ~16 sim cycles each by the earlier cost table, can no longer hide
#       behind the filler).
#     M: (cycles(M) - cycles(U)) within 25 % of the linear mix 1,164/2,048 x (B - U) plus 256 tag reads' cost.
#   If GAP 21 reads near 0, lever 1 cannot move gcc on this core and closes without a design. If it reads near the
#   tag-phase length, the board's 8.3 % ev28 is mostly exposed and a coalescing design is worth its R-74 risk.
# READ 2026-12-03 (tag-expose-21 / -5, .sup/tagx on cf2d4441a): cycles U 98,584 / 96,819, B 129,187 / 127,447, F 98,764 /
#   96,971, M 128,134 / 126,313; ev26 U 0, B 2,048, F 13, M 1,164 (both); ev24 256 in M only; ev28 B 28,495 / 28,602; ev27 0.
#   U is nearly the same at GAP 21 and GAP 5: the stream is store-drain bound in simulation (about 47 cycles per store),
#   so (B - U) / 2,048 = 14.9 cycles per blind tag write at both densities, against 13.9 tag-phase cycles per write: fully
#   exposed. The "at most 3 at GAP 21" prediction MISSED, and its premise (the core is not store-bound at gcc's density)
#   is false in simulation. F +0.2 % on U, as predicted; F's ev26 13 against 8 predicted (5 explained below). One trap,
#   predicted 0: capenter is an illegal instruction on Line B, so the sections run in integer mode (the tag path is
#   address-based; the counts above match the arm design exactly). M has no matched control for its loads.
# FOLLOW-UP (pre-registered before running): tag-expose-64 and -128 space the stores until U stops being store-bound.
#   Predicted: U's cycles rise with GAP once a store's spacing exceeds its drain (~47 cycles); B - U per write then falls
#   below the tag phase, toward 0 when the spacing exceeds drain + tag phase (~62 cycles).
# READ 2026-12-03 (tag-expose-64 / -128, .sup/tagx2 on da8367c99): U 267,235 / 535,603 cycles (130.5 / 261.5 per store,
#   compute-bound), B - U = 3 / 50 cycles over 2,048 writes (0.00 / 0.02 per write), F - U 65 / 8; ev28 per tag write 1.00
#   in B and per tag op 1.0 in M (reads and writes alike); ev26 and ev24 as at GAP 21. The prediction holds in direction
#   (exposure falls to 0 once the spacing exceeds drain + tag phase) and overshoots in sharpness: already 0 at GAP 64.
#   So ev28 = one issue cycle per tag op plus the time the op waits in a contended store path, and in both regimes the
#   wait is what the core loses: (B - U) / (ev28(B) - ev26(B)) = 30,603 / 26,447 = 1.16 at GAP 21, 1.16 at GAP 5, and
#   0 / 0 at GAP 64 and 128. M at GAP 21 does not fit the linear mix (its loads stall the core long enough for the store
#   path to drain); M has no matched control for its loads.
# F's 5 extra tag writes (explained 2026-12-03, from wt_axi_adapter.sv:295-296): the tag byte is CAP_TAG_MEM_BASE +
#   ((paddr - 0x8000_0000) >> 4) and the base is byte 5 of its word, so a 128-byte block's 8 tag bytes straddle two tag
#   words. F's preload of granule 0 installs the word holding granules -5..2 of that block; granules 3..7 of block b sit in
#   block b+1's word. Block 255's granules 3..7 are never covered: 5 blind writes, so 8 + 5 = 13. The prediction assumed
#   word-aligned blocks.
# BARE-KIT IMAGE SIMS (e81878fae, gap-wt .sup/tagkit): B as in-tree, but F's ev26 125 (in-tree 13), M's ev24 232 and
#   ev26 1,212 (256 and 1,164): the bare prologue loads every dword of .data, so part of F, M and R sat in the L1D; a
#   preload that hits the D$ issues no tag read and installs nothing. FIX (this revision, both paths): invalidate the
#   L1D after the marking. PRE-REGISTERED: in-tree counts unchanged (F 13, M 1,164 / 256); the bare images' F and M
#   counts then equal the in-tree ones; B's unchanged everywhere.
# SILICON (board 1, 8cce17865, the bare kit tag-expose-bare-2026-12-03, AS PREDICTED): compute-bound at GAP 21 (41.79
#   cycles per store), X -0.01 / 0.00 at GAP 21 / 64, ev28 = ev26 (no queueing): silicon hides tag writes at gcc's mean.
# BURST ARMS (2026-12-04, pre-registered before their run): the same sections with the stores in bursts of 8 at the mean
#   density of GAP 21, back to back (tag-burst-21-1, GIN 1) or GIN 5 (tag-burst-21-5); and continuous GAP 2
#   (tag-expose-2), the dense reference.
#   PREDICTED in simulation: every count as at GAP 21 (ev26 U 0 / B 2,048 / F 13 / M 1,164, ev24 M 256, ev27 0); X at
#   the saturated value (about 15 cycles per write) in all three, since the simulator saturates already at GAP 21; U
#   within 5 % of GAP 21's U for the two burst arms (the same mean density, simulator store-bound either way). instret
#   of the two burst arms equals GAP 21's (the same instruction count, reordered).
#   On silicon the burst arms are the measurement (the kit's PREREG).
#   Simulation latency is not silicon latency: the testbench delays every AXI beat, so the per-write number is the
#   simulator's; the ratio of exposed to tag-phase cycles is what transfers.

#include "riscv_test.h"
#include "test_macros.h"
#include "asm_insn.h"

#ifndef GAP
#define GAP 21
#endif
/* GIN: instructions per store INSIDE a burst of 8 (one 128-byte block); the mean stays GAP instructions per store.
   Each block is 8 * (GAP - GIN) filler, then 8 x (GIN - 1 filler + sd). GIN = GAP (the default) assembles the same
   code as before GIN existed (an empty .rept): the burst arms of 2026-12-04, the runtime lane's request. */
#ifndef GIN
#define GIN GAP
#endif

#ifdef CAP_MINT_CSMINT
/* Bare kit (silicon has no debug-mint scaffold, and capenter is illegal on Line B): the data capability is minted
   through CSMINT from a descriptor {base, end, perms 0x10f, cursor = base, 0, 0} and an M ldc of it, as the gap kit's
   tests do (capstone-ariane gap-kit fd8b41648). Clobbers a0, a3, a4, a5. The sections run in integer mode either way. */
#define CS_MINT_INTO(REG, LO, HI) \
  .pushsection .data; .balign 16; 77: .zero 64; .popsection; \
  lla a0, 77b; lla a3, LO; sd a3, 0(a0); lla a4, HI; sd a4, 8(a0); li a5, 0x10f; sd a5, 16(a0); \
  sd a3, 24(a0); sd x0, 32(a0); sd x0, 40(a0); addi a5, a0, 48; .insn r 0x5B, 0x1, 0x50, a3, a5, a0; LDC(REG, a5, 0)
#endif

/* one store and its GAP - 1 filler */
#define ST(OFF) .rept GIN - 1; addi t4, t4, 1; .endr; sd x0, OFF(a6)
/* one tag word: 8 stores at 16-byte stride */
#define WORD .rept 8 * (GAP - GIN); addi t4, t4, 1; .endr; ST(0); ST(16); ST(32); ST(48); ST(64); ST(80); ST(96); ST(112)
/* snapshot six counters, mcycle and minstret; END prints the deltas */
#define SNAP  csrr s4, 0xB03; csrr s5, 0xB04; csrr s6, 0xB05; csrr s7, 0xB06; csrr s8, 0xB07; csrr s9, 0xB08; \
              csrr a4, minstret; csrr s10, mcycle
#define END   csrr t0, mcycle; sub t0, t0, s10; CAPPRINT(t0);                                      \
              csrr t0, minstret; sub t0, t0, a4; CAPPRINT(t0);                                     \
              csrr t0, 0xB03; sub t0, t0, s4; CAPPRINT(t0);                                        \
              csrr t0, 0xB04; sub t0, t0, s5; CAPPRINT(t0);                                        \
              csrr t0, 0xB05; sub t0, t0, s6; CAPPRINT(t0);                                        \
              csrr t0, 0xB06; sub t0, t0, s7; CAPPRINT(t0);                                        \
              csrr t0, 0xB07; sub t0, t0, s8; CAPPRINT(t0);                                        \
              csrr t0, 0xB08; sub t0, t0, s9; CAPPRINT(t0)
/* a6 = s2 + (sym - reg_lo) */
#define AT(REG, SYM) lla a2, reg_lo; lla a3, SYM; sub t0, a3, a2; CINCOFFSET(REG, s2, t0)

.option norvc

.section .text.init
.globl _start
_start:

  li   gp, 1
  csrwi mie, 0
  la   t0, trap_handler
  csrw mtvec, t0
  li   s11, 0                   # trap count

#ifdef CAP_MINT_CSMINT
  CS_MINT_INTO(s2, reg_lo, reg_hi)   # the data region: NONLIN, every right
#else
  lla  a0, _start
  lla  a1, _end_of_text
  CAPENTER(a0, a1)

  CAPCREATE(s2)                 # the data region: NONLIN, all permissions
  li   t0, CAP_TYPE_NONLIN
  lla  a2, reg_lo
  lla  a3, reg_hi
  CAPTYPE(s2, t0)
  CAPBOUND(s2, a2, a3)
  li   t0, CAP_PERM_ALL
  CAPPERM(s2, t0)
#endif

  # mark B, F, M and R (32 pages, contiguous): one capability at each page's first granule
  AT(a6, reg_b)
  li   t1, 4096
  li   t2, 32
1:
  STC(a6, s2, 0)
  CINCOFFSET(a6, a6, t1)
  addi t2, t2, -1
  bnez t2, 1b
  fence
  # invalidate the L1D (CSR_DCACHE enable cleared and set: the miss unit's FLUSH), so every preload below misses and
  # issues its tag read whatever the D$ held before (the bare kit's prologue reads all of .data; see the READ notes)
  csrw 0x7c1, x0
  li   t3, 1
  csrw 0x7c1, t3

  li   t0, 24
  csrw 0x323, t0                # mhpmevent3 = tag read issued
  li   t0, 26
  csrw 0x324, t0                # mhpmevent4 = tag write issued
  li   t0, 28
  csrw 0x325, t0                # mhpmevent5 = cycles in a tag phase
  li   t0, 6
  csrw 0x326, t0                # mhpmevent6 = stores
  li   t0, 14
  csrw 0x327, t0                # mhpmevent7 = scoreboard full
  li   t0, 27
  csrw 0x328, t0                # mhpmevent8 = page fill started (control: 0 in every section)
  li   t3, 128

  # ---------------------------------------------------------------- U
  AT(a6, reg_u)
  li   t2, 256
  SNAP
2: WORD
  CINCOFFSET(a6, a6, t3)
  addi t2, t2, -1
  bnez t2, 2b
  fence
  END

  # ---------------------------------------------------------------- B
  AT(a6, reg_b)
  li   t2, 256
  SNAP
3: WORD
  CINCOFFSET(a6, a6, t3)
  addi t2, t2, -1
  bnez t2, 3b
  fence
  END

  # ---------------------------------------------------------------- F: preload every tag word, then the stream
  AT(a6, reg_f)
  li   t2, 256
4: ld   t5, 8(a6)
  CINCOFFSET(a6, a6, t3)
  addi t2, t2, -1
  bnez t2, 4b
  fence
  AT(a6, reg_f)
  li   t2, 256
  SNAP
5: WORD
  CINCOFFSET(a6, a6, t3)
  addi t2, t2, -1
  bnez t2, 5b
  fence
  END

  # ---------------------------------------------------------------- M: preload words with i mod 7 < 3; one R load per word
  AT(a6, reg_m)
  li   t2, 0
  li   t6, 7
6: remu t5, t2, t6
  li   t0, 3
  bgeu t5, t0, 7f
  ld   t5, 8(a6)
7: CINCOFFSET(a6, a6, t3)
  addi t2, t2, 1
  li   t0, 256
  bltu t2, t0, 6b
  fence
  AT(a6, reg_m)
  AT(a7, reg_r)
  li   t2, 256
  SNAP
8: ld   t5, 8(a7)
  CINCOFFSET(a7, a7, t3)
  WORD
  CINCOFFSET(a6, a6, t3)
  addi t2, t2, -1
  bnez t2, 8b
  fence
  END

  CAPPRINT(s11)                 # trap count: 0
  CAP_PASS(s0)

.align 4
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
.align 12
reg_lo:
reg_u:
  .zero 32768
reg_b:
  .zero 32768
reg_f:
  .zero 32768
reg_m:
  .zero 32768
reg_r:
  .zero 32768
reg_hi:
RVTEST_DATA_END
