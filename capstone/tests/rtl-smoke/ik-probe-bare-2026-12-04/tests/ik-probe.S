# See LICENSE for license details.
# Instruction names are lower case in comments because this file goes through cpp (a macro name followed by a parenthesis is a call).
#*****************************************************************************
# ik-probe.S -- the I-side miss penalty, for k: the cost of one more AXI beat per I$ refill (rtl lane, 2026-12-04)
#-----------------------------------------------------------------------------
#
# Why: the next bitstream (llvm-capstone land/rtl-nb-scope 660dbee39b21) widens the I$ line from 16 to 64 bytes on Full,
# +Spatial and Plain. A 64-byte refill reads 8 AXI beats where a 16-byte one reads 2, and the I$ sees the line only after
# the last beat (wt_axi_adapter.sv :1471), so a miss costs 6 beats more. k, the core cycles per extra beat, decides
# whether the change pays (break-even k ~ 3.4 for Full, 2026-12-03-icache-64b-lineb.md). Simulation cannot measure k
# (its memory model delays every beat); this probe measures the per-miss penalty on silicon, on every seal, with the
# SAME image: on 16-byte seals now, on the 64-byte seals later; k = (P64 - P16) / 6.
#
# Plain RV64 in M only: no capability instruction, no Capstone CSR, bare translation (no ITLB). It runs unchanged on
# the Full, +Spatial and Plain cores; HPM events 1 (L1I misses), 16 (L1I accesses) and 15 (fetch empty) have the same
# numbers in both trees' perf_counters.sv.
#
# Body: REPS times, for each straight-line block (FOOT_A = 24 KiB, which the 32 KiB I$ holds; FOOT_B = 40 KiB, which it
# does not), a COLD pass right after fence.i (which flushes the I$) and then a WARM pass, each bracketed by reads of
# mcycle, minstret and mhpmcounter3-5. The blocks are 64-byte aligned, uncompressed addi, ending in ret.
# The recorder (CAPPRINT, plain M stores) prints 21 values: for sections C24, W24, C40, W40 in turn, the sums over REPS
# of cycles, instret, ev1, ev16, ev15; then REPS.
# The reading: penalty per miss P = (cycles C24 - cycles W24) / (ev1 C24 - ev1 W24) -- the same instructions, the cold
# pass paying one refill per line -- and fetch-empty per miss likewise.
#include "riscv_test.h"
#include "test_macros.h"
#include "asm_insn.h"

#ifndef REPS
#define REPS 8
#endif
#define FOOT_A 24
#define FOOT_B 40

#define RD(c, i, m1, m16, m15) csrr c, mcycle; csrr i, minstret; csrr m1, 0xB03; csrr m16, 0xB04; csrr m15, 0xB05
#define ACC(r, off) ld a2, off(a1); add a2, a2, r; sd a2, off(a1)
#define MEAS(BLK, SEC) \
    RD(s2, s3, s4, s5, s6); jal ra, BLK; RD(s7, s8, s10, s11, a0); \
    lla a1, acc; addi a1, a1, 40 * SEC; \
    sub s7, s7, s2; ACC(s7, 0); sub s8, s8, s3; ACC(s8, 8); sub s10, s10, s4; ACC(s10, 16); \
    sub s11, s11, s5; ACC(s11, 24); sub a0, a0, s6; ACC(a0, 32)

RVTEST_RV64M
RVTEST_CODE_BEGIN

    li t0, 1;  csrw 0x323, t0          # mhpmevent3 = L1I misses
    li t0, 16; csrw 0x324, t0          # mhpmevent4 = L1I accesses
    li t0, 15; csrw 0x325, t0          # mhpmevent5 = fetch empty
    li a3, REPS
1:  fence.i
    MEAS(blk_a, 0)                     # C24
    MEAS(blk_a, 1)                     # W24
    fence.i
    MEAS(blk_b, 2)                     # C40
    MEAS(blk_b, 3)                     # W40
    addi a3, a3, -1
    bnez a3, 1b

    lla a4, acc; li a5, 20
2:  ld a6, 0(a4); CAPPRINT(a6); addi a4, a4, 8; addi a5, a5, -1; bnez a5, 2b
    li a6, REPS; CAPPRINT(a6)
    RVTEST_PASS                        # on the board: CAP_PASS, the UART report (inc/asm_insn.h)

    .align 6
blk_a:
    .option push
    .option norvc
    .rept (FOOT_A * 256 - 1)
    addi t4, t4, 1
    .endr
    ret
    .option pop

    .align 6
blk_b:
    .option push
    .option norvc
    .rept (FOOT_B * 256 - 1)
    addi t4, t4, 1
    .endr
    ret
    .option pop

RVTEST_CODE_END

  .data
RVTEST_DATA_BEGIN
  TEST_DATA
  .align 3
acc:
  .zero 160
RVTEST_DATA_END
