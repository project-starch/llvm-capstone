# ik-probe-bare-2026-12-04: the I-side refill penalty per seal, for k (PREREG)

*rtl lane, 2026-12-04. Written and pushed before any board run. The runtime lane asked for it (the next bitstream's
scope note, llvm-capstone land/rtl-nb-scope 660dbee39b21, risk 2) so that k is a paired reading: the same image on the
16-byte seals now and on the 64-byte seals later.*

## The question

The next bitstream widens the I$ line from 16 to 64 bytes on Full, +Spatial and Plain. A 64-byte refill reads 8 AXI
beats where a 16-byte one reads 2. The I$ sees the line only after the last beat (wt_axi_adapter.sv :1471, no
critical-word-first), so each miss costs 6 beats more.
- k is the cost of one extra beat in core cycles. Break-even is about 3.4 for Full and 4.8 for the Full − Plain
  excess (`2026-12-03-icache-64b-lineb.md`).
- Simulation cannot measure k, because its memory model delays every beat. Only silicon can.
- k = (P64 − P16) / 6, where P is the refill penalty this probe reads on each seal.

## The image

One plain-RV64 M-mode image, `ik-probe.bin`, with no capability instruction and no Capstone CSR.
- `build.sh` checks that no custom-0/1/2/3 opcode appears in any executable section.
- Bare translation, so no ITLB.
- HPM events 1 (L1I misses), 16 (L1I accesses) and 15 (fetch empty) have the same numbers in both trees'
  perf_counters.sv. So the same binary runs on every Full, +Spatial and Plain seal.
- The wrapper is inc/ from tag-burst-bare-2026-12-04: the plain M-store recorder, and the UART report through CAP_PASS.

| image | bytes | sha256 (16) | board_rec | BEGIN id |
|---|---|---|---|---|
| ik-probe | 82,048 | a4eb7a88ad04eb36 | 0x800130c0 | 'K' (75) |

**Body** (tests/ik-probe.S). REPS = 8 times:
1. fence.i, which flushes the I$;
2. a COLD pass over a 24 KiB straight-line block of uncompressed addi, 64-byte aligned (the 32 KiB I$ holds it);
3. a WARM pass over the same block;
4. fence.i again;
5. cold and warm passes over a 40 KiB block (which the I$ cannot hold).

Each pass is bracketed by reads of mcycle, minstret and mhpmcounter3-5.

**Report:** SR 21. For sections C24, W24, C40 and W40 in turn, the sums over the 8 reps of cycles, instret, ev1, ev16
and ev15. Then REPS.

## Grading (grade-ik-probe.py, every expectation read from expected-vector.json and seals.json)

- **VOID:** no capture, SR != 21, an SV count != SR, or REPS != 8.
- **MISS (FAIL-E):** any of the four instret sums differs from expected-vector.json. The instruction stream is the same
  on every seal, so these values are exact.
- **MISS (line):** C24's misses per rep fall outside the band for the seal's line width:
  - [1536, 1600] at 16 bytes: 24 KiB / 16 = 1,536 lines, plus the measurement code's own;
  - [384, 416] at 64 bytes.

  This doubles as a check of which bitstream is resident.
- **MISS (warm):** W24's misses per rep are above 4, so the 24 KiB block did not stay resident.
- **Readings** (reported, not graded by the grader):
  - **P**, the refill penalty in cycles = (cycles C24 − cycles W24) / (ev1 C24 − ev1 W24);
  - **FE**, fetch-empty cycles per refill, computed the same way;
  - the 40 KiB pair;
  - cycles per rep for each section.
- **k-pair:** `grade-ik-probe.py --k <session16> <seal16> <session64> <seal64>` grades both runs and prints
  k = (P64 − P16) / 6.

## Predictions (written before any board run)

1. **On every 16-byte seal** (b42c8c644, 8cce17865, eb0eed044, c2733742c):
   - instret exact;
   - C24 misses per rep inside [1536, 1600];
   - W24 at most 4 per rep.
2. **P16 is the same on the Full and Plain 16-byte seals within ±10 %.** Both reach DRAM through the same
   wt_axi_adapter I$ path, clock converter and MIG.
   - The Line B adapter's tag-path additions do not touch the I$ read (2026-12-03-icache-64b-lineb.md).
   - A difference above 10 % is a finding about the adapters, to be read before k is.
3. **P16 lies in [15, 45] cycles.** Silicon's references:
   - a 16-byte D$ miss costs 39.2 cycles (E4);
   - the runtime lane's HPM pass D reads about 21-24 cycles per extra L1I miss.
   
   A sequential, line-by-line miss stream may overlap less than either.
4. **On the 64-byte seals (nb-full, nb-spatial, nb-plain, when they exist):**
   - C24 misses per rep inside [384, 416];
   - k = (P64 − P16) / 6 in [0.5, 2], expected 1 from the clock arithmetic (one MIG-side burst of 8 beats takes about
     one 25 MHz core cycle).
   - k at or above 3.4 means the 64-byte line does not pay on Full, and is reported as such.
5. **Simulation vectors** (image sims of the ELF that images/ik-probe.bin was cut from; the harness is per row): the
   table below. Both Plain rows ran in the stock harness (no S12_MEM_DELAY: the Plain testbench's memory has no
   added delay), so their P is not even the testbench's 12-cycle beat. Sums over the 8 reps:

   | tree | harness | C24 cycles / instret / ev1 | W24 ev1 | C40 / W40 ev1 | C24 misses per rep |
   |---|---|---|---|---|---|
   | nb-plain 02aef4d75 (64 B) | stock, delay 0 | 98,520 / 49,200 / 3,072 | 8 | 5,120 / 1,808 | 384 |
   | c2733742c (16 B) | stock, delay 0 | 110,704 / 49,200 / 12,304 | 16 | 20,492 / 7,118 | 1,538 |
   | b42c8c644 (16 B; gap-wt d1bada358, core = b42c8c644) | Capstone, S12_MEM_DELAY 12 | 676,320 / 49,200 / 12,304 | 8 | 20,492 / 7,087 | 1,538 |
   | eb0eed044 (16 B), run comb-wt .sup/kiteb0 | Capstone, S12_MEM_DELAY 12 | 676,320 / 49,200 / 12,304 | 8 | 20,492 / 7,087 | 1,538 |
   | nb-full 8b8bb0ae8 (64 B), run nbf-wt .sup/kitnbf3 | Capstone, S12_MEM_DELAY 12 | 483,600 / 49,200 / 3,072 | 8 | 5,123 / 1,812 | 384 |
   | nb-spatial 282cbfa6b (64 B), run nbs-wt .sup/kitnbs3 | Capstone, S12_MEM_DELAY 12 | 483,600 / 49,200 / 3,072 | 8 | 5,123 / 1,812 | 384 |

   The instret sums are 49,200 / 49,200 / 81,968 / 81,968 on every row, Plain and Capstone harness alike:
   expected-vector.json. With the 12-cycle beat, b42c8c644's sim P is (676,320 - 99,472) / (12,304 - 8) = 46.9 cycles. In simulation P is the testbench's per-beat
   cost, not silicon's. Only the instret sums and the miss bands transfer.
   - The three rows below b42c8c644's were added 2026-12-04, after the next-bitstream seals were graded and before any
     board run of this image on them. Each is an image sim of the kit's ELF on that tree, rtl dirty=no, time_out
     20,000,000 (eb0eed044) or 8,000,000 (the nb seals); the image spins after about 2.45 M cycles.
   - eb0eed044's row equals b42c8c644's in every column.
   - nb-full's and nb-spatial's rows are identical to each other and read the 64-byte band (384 per rep). Their sim P
     is 125.7 cycles against 46.9 at 16 bytes. The AXI data path is 64 bits (CVA6ConfigAxiDataWidth), so a refill is
     8 beats instead of 2, and the sim's k is (125.7 - 46.9) / 6 = 13.1 cycles per extra beat: the testbench's
     12-cycle memory delay shows up per beat. On silicon k measures what the MIG and the clock converter add per
     extra beat, which simulation does not model, so the sim's k says nothing about prediction 4.
   - Both nb rows grade AS PREDICTED through grade-ik-probe.py with the seal's 64-byte entry in seals.json.

## Runs

The runtime lane schedules them:
- b42c8c644 on board 1 or 3 between sessions, where it is resident;
- c2733742c and eb0eed044 with the next flash session;
- 8cce17865 if trivial.

A board session that has its own control runs this image after it. The probe's instret check is its own positive
control on the image: a wrong image or a wrong load cannot read the exact sums.
