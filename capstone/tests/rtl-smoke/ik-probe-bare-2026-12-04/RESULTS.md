# ik-probe-bare-2026-12-04: RESULTS

*rtl lane, 2026-12-05. The pre-registration is PREREG.md, pushed before any board run at 7c878b9de413 (sim rows
added at 43a99dea5436, also before any run on those seals).*

## Silicon readings

The board lane ran three sessions. Each was re-graded here by `grade-ik-probe.py` from the raw `uart.txt`; the raw
captures stay off the repo.

| seal | line | board, session | P (cycles/refill) | FE/refill | C24 misses/rep | W24 cycles/rep | grade |
|---|---|---|---|---|---|---|---|
| b42c8c644 | 16 B | board 1, ikp-b1-20261204T0745 | 18.18 | 21.19 | 1538.0 | 12,331.5 | AS PREDICTED |
| 8b8bb0ae8 (nb-full) | 64 B | board 3, nfP1-b3-20261204T1112 (image 05) | 12.24 | 15.13 | 384.0 | 12,297.0 | AS PREDICTED |
| 02aef4d75 (nb-plain) | 64 B | board 1, nbpP1-b1-20261204T0906 | 12.24 | 15.13 | 384.0 | 12,297.0 | AS PREDICTED |

- **Every graded key holds:** instret exact, line band, warm ≤ 4.
- **Prediction 2 has no reading.** P16 on Plain needs c2733742c, and no ik-probe has run on that seal (the board
  lane searched every session).
- **Prediction 3 holds:** P16 = 18.18 lies in [15, 45].
- **Prediction 4 MISSED:**
  - `--k` prints k = (12.24 − 18.18) / 6 = −0.99, outside [0.5, 2];
  - the C24 band holds (384.0 per rep).

## Disposition: the k formula is WITHDRAWN

"k = (P64 − P16) / 6 is the cost of one extra beat" (PREREG, *The question* and prediction 4) was wrong.

- **P is not the refill latency L.** P is the stall the core sees per refill: L minus H, the part the instruction
  queue hides.
- **Why there is hiding:** the backend runs this addi stream at 2.0 CPI (W24 above, 6,144 instructions per rep), so
  the front end runs ahead between misses.
- **Why H depends on the line width:**
  - a 64-byte line holds 16 instructions, so the queue fills before the next miss issues;
  - a 16-byte line holds 4, so misses come back to back.
- **So the formula measured k − ΔH/6.** The −0.99 says ΔH > 6k. It says nothing about a beat's cost.

The same error priced a 64-byte miss as "24 + 6k" in the 64-byte I$ sizing note. That pricing was retracted on dev at
8922caae5c32.

## H measured in simulation, and the corrected estimate of k

**Method:**
- Runs: the kit's ELF (sha256 989ca3f1…) in the Capstone harness at S12_MEM_DELAY 0-4 and 12, on the two silicon
  Full trees:
  - gap-wt d1bada358, core = b42c8c644, 16 B;
  - 8b8bb0ae8, 64 B.
- **Instrument:** a testbench-only print, under `IKP_TRACE`, inserted before `endmodule` of `ariane_testharness.sv`
  and removed after the runs. The core RTL was unchanged. It records each I$ refill's latency L, from the request
  accepted (`i_cva6_icache.mem_data_req_o & mem_data_ack_i`) to the fill ack (`mem_rtrn_vld_i` with
  `rtype == ICACHE_IFILL_ACK`). Path: `i_ariane.i_cva6.gen_cache_wt.i_cache_subsystem`.
- **P** comes from the vector, through the grader.
- **Control:** both d = 12 vectors are identical to the kit's earlier image sims, so the print perturbed nothing.

| tree | delay | fills | L mean | P | H = L − P |
|---|---|---|---|---|---|
| 16 B | 12 | 40,241 | 50.09 | 46.91 | 3.18 |
| 16 B | 4 | 40,241 | 26.03 | 22.97 | 3.06 |
| 16 B | 3 | 40,241 | 23.02 | 19.97 | 3.05 |
| 16 B | 2 | 40,241 | 20.01 | 16.98 | 3.03 |
| 16 B | 0 | 40,299 | 8.00 | 5.00 | 3.00 |
| 64 B | 12 | 10,146 | 140.10 | 125.73 | 14.37 |
| 64 B | 4 | 10,153 | 68.02 | 53.35 | 14.67 |
| 64 B | 2 | 10,152 | 50.00 | 35.26 | 14.74 |
| 64 B | 1 | 10,141 | 23.00 | 8.11 | 14.89 |
| 64 B | 0 | 10,131 | 14.00 | 1.56 | 12.44 (L below the hiding window, so P is floored) |

- **H does not move with latency** once L exceeds the hiding window:
  - 3.03-3.18 at 16 B over L = 8-50;
  - 14.37-14.89 at 64 B over L = 23-140.
  
  So ΔH is about 11.5 cycles. The 64-byte window saturates between L = 14 and L = 23.
- **The delays 1-3 were run to bracket silicon's latencies:**
  - silicon's P16 of 18.18 lies between the 16-byte d = 2 and d = 3 points;
  - silicon's L64 (~27, below) lies between the 64-byte d = 1 and d = 2 points.
- **The core-side refill at zero memory delay:** L is 8 at 16 B and 14 at 64 B, one cycle per extra beat.

**Silicon estimate.** Same RTL, and W24 per rep agrees with simulation to under 1 %, so the backend CPI is the same.
Applying the simulated H to the silicon P:
- L16 ≈ 18.18 + 3.03-3.18 = 21.2-21.4 cycles;
- L64 ≈ 12.24 + 14.74-14.89 = 27.0-27.1 cycles;
- **k ≈ 0.94-0.99 cycles per extra beat.** This is an estimate from silicon P plus simulated H, not a silicon reading.
  It agrees with the clock-arithmetic expectation of 1 and lies inside prediction 4's band.

**What it rests on:**
- H transfers from simulation, because the hiding is core-side.
- H at silicon's latencies was measured directly, by the bracketing points above, not extrapolated.
- Each tree's mean L stands in for its latency distribution.

## What to price with

- **The per-miss cost a workload sees is L − H(workload)**, not L. This probe's straight-line 2.0-CPI stream hides
  more than branchy code, or code at a lower CPI.
- **So P64 = 12.24 is a lower bound** on a real program's cost per 64-byte miss, not a price. The refill latency
  L64 ≈ 27 cycles (L16 ≈ 21) is the upper bound.
- **What k does not touch:** the second-level verdict-cache price ("L2 clears the line by at least 2.47x"). The
  runtime lane traced it to an rtl-lane estimate built on D-side miss cycles, not on k.
