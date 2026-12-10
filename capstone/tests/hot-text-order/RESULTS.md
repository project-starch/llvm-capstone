# Hot-text order on gcc train01: results (2026-12-10)

Pre-registration: PREREG.md in this folder (587a1577b122), pushed before any boot.

**The count-order rule fails. The order RAISES both arms' I$ and ITLB misses in the model, so there is no board
pair (step C).**
- What it does produce is a linker effect that favours Capstone. The order brings hot callers within `jal` range of
  their callees, so more calls relax:
  - Capstone's instruction count falls 0.394 %, Plain's 0.153 %.
- What it costs is phase locality. Today gcc's passes sit together by source file; sorted by total count, each
  pass's functions are scattered across the hot region:
  - ITLB misses rise 78 % on Capstone and 94 % on Plain (model);
  - L1I misses rise 6.4 % and 16.2 %.

## Step A: the model's positive control (rule A passes)

Each boot ran on its census run's own footing, with mixpc and both cache models in the one boot. Every boot reads
rc=0.

| boot | instructions | L1I misses (64 B lines) | /ki | ITLB misses | /ki | L1I /ki (16 B lines) |
|---|---:|---:|---:|---:|---:|---:|
| LP64D | 12,063,094,435 | 76,429,483 | 6.336 | 35,188,803 | 2.917 | 10.176 |
| LP64D repeat | 12,063,094,459 | 76,492,888 | 6.341 | 35,193,331 | 2.917 | 10.187 |
| PLM | 10,846,285,134 | 40,960,725 | 3.776 | 27,782,150 | 2.561 | 4.812 |
| PLM repeat | 10,845,611,078 | 40,877,469 | 3.769 | 27,777,798 | 2.561 | 4.800 |

- **Rule A:** Capstone/Plain L1I per 1,000 is **1.678**, against the bar of 1.10 (the board reads 1.38), so the
  model sees a Capstone excess. Prediction [1.10, 1.8]: held.
- **Repeat spread:**
  - L1I: 0.0053/ki on Capstone and 0.0074/ki on Plain, so gate 3's threshold is 0.015/ki. Prediction below 2 %:
    held (0.08 % and 0.20 %).
  - ITLB: at most 0.0004/ki.
- **Calibration against the board** (nb-plain gcc train01, runtime's nbhpm):
  - Plain L1I is 0.435× the board's 8.691/ki. Prediction [0.5, 2]×: MISSED. The model is true LRU with no
    prefetch, while CVA6 replaces pseudo-randomly, and the board's count may include fetches the window leaves out.
  - Plain ITLB is 0.70× the board's 3.656/ki. Prediction [0.5, 2]×: held.
  - Full's ITLB was never read on the board, so the Capstone ITLB model is uncalibrated (see below).
- **Deviation:** the PREREG said CTL=1 for each Step A boot.
  - For LP64D that check cannot pass. Its census run is B5TL1's, so the rebuilt initramfs differs from it in exactly
    one file, the native under test (same-initramfs.py, stopped twice).
  - The LP64D boots ran without CTL. PLM's ran with it and passed.

## Step B: the arms

| arm | strip.dom / exe sha256 | built |
|---|---|---|
| LFS | 9333587c5f26e00c | perf/cclever/build-arm.sh, LP64D's flags + `-ffunction-sections` (386 objects) |
| LFO | c2a9899eb5cf1ee9 | LFS's objects relinked with the order by LFO's own SDK copy |
| PFS | 19dd91c9049809f2 | plain-cc-matched + `-ffunction-sections`, runcpu label plain-hfs |
| PFO | 479816e288a3ec58 | plain-cc-fs + the order at link, runcpu label plain-hfo; its 387 objects equal PFS's byte for byte |

Each booted native matched its exe by hash.

**The order applied** (ordcheck.py, this folder, against each arm's order file):

| arm | names out of sequence | hot 90 % now spans | was (FS) |
|---|---:|---|---|
| PFO | 0 | 1.13 MB | 5.35 MB |
| LFO | 26 | 1.35 MB | 7.52 MB |

- All 26 LFO names are libc or runtime functions that share one `.text` per object in Capstone's libc (malloc's
  object, stdio, the TLS and start-up code), plus `_start`, which the linker script places first. That is the
  granularity difference the PREREG recorded. Every gcc function is in sequence.
- Negative control: the FS builds and today's controls read 1,955-1,969 names out of sequence each, and exit 1.
- lld warned "unable to order discarded symbol" for 8 names on LFO and 11 on PFO. These are symbols in sections the
  link discards.

| arm | instructions | vs control | L1I (64 B) /ki | ITLB /ki | L1I (16 B) /ki | outputs |
|---|---:|---:|---:|---:|---:|---|
| LFS | 12,058,709,142 | −0.036 % | 6.176 | 3.071 | 9.720 | SAME |
| LFO | 12,011,165,462 | −0.430 % | 6.596 | 5.492 | 10.256 | SAME |
| PFS | 10,846,209,692 | −0.0007 % | 3.856 | 2.817 | 5.000 | SAME |
| PFO | 10,829,645,078 | −0.153 % | 4.487 | 5.475 | 5.236 | SAME |

**The instruction changes are call relaxation, to the instruction.**
- Capstone: LFO executes 47,543,673 fewer `auipc` than LFS, and runs 47,543,680 fewer instructions. LFS executes
  4.31 M fewer than LP64D.
- Plain: PFO executes 17.78 M fewer `auipc` than PFS, against 16.56 M fewer instructions. The rest is within
  Plain's boot noise.
- Statically the order relaxes FEWER calls on both arms (`jal`: Capstone 63,188 → 50,124, Plain 71,369 → 60,693;
  fncmp.py). It loses cold-site relaxations and gains hot ones.

### Gates

1. **Instruction count: MISSED on both arms.**
   - Capstone: LFS −0.036 % and LFO −0.430 %, against ±0.001 %.
   - Plain: PFO −0.153 %, against ±1×10⁻⁴.
   - The cause is relaxation, as shown above, not a code change.
2. **Outputs equal: held** on all four arms.
3. **The cache gate: NOT a pass.**
   - The formula is satisfied: ΔC − ΔP = −0.394 − (−0.624) = +0.230/ki, above the 0.015/ki threshold.
   - But the gate's premise is false. It asks the order to remove more of Capstone's misses, and it removes none:
     LFO/LFS misses 1.064, PFO/PFS 1.162. The positive difference comes only from Plain degrading more.
   - At 16 B lines the sign flips (ΔC − ΔP = −0.267/ki).
   - ITLB likewise: ΔC − ΔP = +0.251/ki, with misses ×1.78 on Capstone and ×1.94 on Plain.
   - So step C does not follow.
   - **The lesson:** a gate on a difference of deltas needs a sign condition on the treatment arm, or it fires when
     both arms get worse.

### Predictions, graded

| prediction | reading | grade |
|---|---|---|
| Gates 1 and 2 hold | gate 1 fails, gate 2 holds | MISSED |
| \|ΔC\| below 0.5/ki | 0.394 | held |
| \|ΔP\| below 0.5/ki | 0.624 | MISSED |
| The order removes 20-60 % of TPKI | it adds 78 % (Capstone) and 94 % (Plain) | MISSED badly |
| ΔC > ΔP on TPKI | −2.40 > −2.65 | holds by the formula; the mechanism it assumed (removal) is refuted |

## Pricing the net effect

The board counts that are available: Full 45.76 G cycles, Plain 34.75 G (nbhpm, gcc train01).
- **Saving:** Capstone's 47.5 M fewer instructions is at most about 0.10 % of Full's cycles; Plain's 16.6 M is about
  0.05 %.
- **Cost:** the model adds 28.9 M ITLB and 4.75 M L1I misses to Capstone. At 20 cycles per ITLB miss that is about
  1.3 % of Full's cycles, more than ten times the saving.
- **Break-even:** at about 1.6 cycles per ITLB miss with no L1I cost.
- On Plain the same arithmetic gives a 1.7 % cost. So any plausible miss cost makes both arms slower, whatever the
  Full/Plain ratio does. That is not a lever.

## Does not establish

- **Cycles.** No board run was made, and the models price no miss.
- **Capstone's ITLB.** The model uses 4 KiB pages for every user fetch, the domain window included. If capstone_vm
  maps domain text with larger pages, Capstone's ITLB readings are the model's artefact. Plain's are calibrated
  (0.70× the board).
- **Address aliasing.** Both models key fetches by virtual address with no ASID, so another process in the window
  would alias. That is the same on FS and FO.
- **Other orders.** An order that keeps file or call-graph locality while compressing the hot span is a different
  rule, and needs its own addendum.
- **A held-out input.** The order was trained on the input it was measured on.

## Tools added

- ordcheck.py: did the link apply the order (exit 0 / 1 / 2 for no data).
- fncmp.py: per-function mnemonic sequences of two links, and their call-instruction totals.

Not committed (host paths): build-cap-hto.sh, build-plain-hto.sh, plain-cc-fs, plain-cc-fo and run-ic.sh
(d01f309673077714).

## Addendum 1: rule (a), whole objects by twin count (pre-registered at 556a670d5b27)

| arm | native sha256 | instructions | vs control | L1I (64 B) /ki | ITLB /ki | L1I (16 B) /ki | outputs |
|---|---|---:|---:|---:|---:|---:|---|
| LP64D (step A) | 7a118d100a49b69e | 12,063,094,435 | | 6.3358 | 2.9171 | 10.176 | |
| LOO | b0f7226beb7d85bb | 12,017,896,730 | −0.3747 % | 6.2447 | 3.0854 | 10.056 | SAME |
| PLM (step A) | d11c11ae6c4a2727 | 10,846,285,134 | | 3.7765 | 2.5614 | 4.812 | |
| POO | 243d203df8d64622 | 10,835,135,625 | −0.1028 % | 4.0300 | 2.8968 | 4.924 | SAME |

**The order applied.** ordcheck.py names one symbol out of sequence on LOO, `_start`, which the linker script places
first, and none on POO. The unordered controls read 193 and 173.

### Gates

1. **Outputs SAME: held.**
2. **Instruction ratio: PASS.** (LOO/LP64D) / (POO/PLM) − 1 = **−0.272 %**, against the ≤ −0.2 % bar.
3. **No Capstone regression: FAILS on the ITLB.**
   - L1I passes: 6.2447/ki against the bar of 6.3358 + 0.015.
   - ITLB fails: 3.0854/ki against the bar of 2.9171 + 0.0008, a 5.8 % rise.
4. **Call relaxation only: held.** ΔIN minus Δ executed `auipc` leaves:
   - Capstone −15 instructions (1.2×10⁻⁹);
   - Plain −141,815 (1.3×10⁻⁵, inside Plain's 1×10⁻⁴).

**Verdict: no step C under rule (a).**

The Capstone-favourable part is real:
- Capstone runs 45.2 M fewer instructions (all of them `auipc` of relaxed calls), with 1.38 M fewer L1I misses and
  1.89 M more ITLB misses.
- Plain runs 11.1 M fewer instructions, with 2.70 M more L1I misses and 3.61 M more ITLB misses.

### Predictions, graded

| prediction | reading | grade |
|---|---|---|
| Gates 1 and 4 hold | both hold | held |
| Capstone instructions fall 0.05-0.30 % | 0.375 % | MISSED, larger |
| Plain instructions fall 0.02-0.12 % | 0.103 % | held |
| Gate 2 fails | it passes | MISSED |
| L1I within ±10 % on both arms | −1.4 % and +6.7 % | held |
| ITLB within [−30 %, +15 %] | +5.8 % and +13.1 % | held |
| Gate 3 better than even | it fails | MISSED |

## Addendum 2: rule (b), lld's call-graph order (pre-registered at e922e534be8e)

**Rule (b) passes all four gates, so it goes to step C, the board.**

| arm | native sha256 | instructions | vs control | vs its FS arm | L1I (64 B) /ki | ITLB /ki | outputs |
|---|---|---:|---:|---:|---:|---:|---|
| LP64D (step A) | 7a118d100a49b69e | 12,063,094,435 | | | 6.3358 | 2.9171 | |
| LFS (step B) | 9333587c5f26e00c | 12,058,709,142 | −0.036 % | | 6.1764 | 3.0710 | SAME |
| LCG | 8ca00740cf8e59b4 | 11,991,891,878 | **−0.590 %** | −0.554 % | **5.9919** | **2.2046** | SAME |
| PLM (step A) | d11c11ae6c4a2727 | 10,846,285,134 | | | 3.7765 | 2.5614 | |
| PFS (step B) | 19dd91c9049809f2 | 10,846,209,692 | −0.0007 % | | 3.8559 | 2.8167 | SAME |
| PCG | 42ff05a80a92e5f3 | 10,808,303,231 | **−0.350 %** | −0.349 % | **3.6517** | **1.8764** | SAME |

### Gates

1. **Outputs SAME: held.**
2. **Instruction ratio: PASS.** (LCG/LP64D) / (PCG/PLM) − 1 = **−0.241 %**, against ≤ −0.2 %.
3. **No Capstone regression: PASS.**
   - L1I 5.9919/ki, against the bar of 6.3508: 5.4 % below LP64D.
   - ITLB 2.2046/ki, against the bar of 2.9179: 24.4 % below LP64D.
4. **Call relaxation only, against the FS arm: PASS.**
   - Capstone: ΔIN − Δ`auipc` = −20 instructions (1.7×10⁻⁹).
   - Plain: +977,995 (9.0×10⁻⁵), just inside the 1×10⁻⁴ bound. Plain's boots of one image move by up to 7×10⁻⁵.

The order also helps Plain: its instructions fall 0.35 %, L1I 3.3 % and ITLB 27 %. The rule is applied identically to
both arms, so Full/Plain moves only by what Capstone gains beyond that.

### Predictions, graded

| prediction | reading | grade |
|---|---|---|
| Gates 1 and 4 hold | both hold | held |
| Capstone instructions fall 0.35-0.45 % | 0.590 % | MISSED, larger |
| Plain instructions fall 0.10-0.20 % | 0.350 % | MISSED, larger |
| L1I falls against FS on both arms | 6.18 → 5.99 and 3.86 → 3.65 | held |
| Capstone ITLB within [−20 %, +10 %] of LP64D | −24.4 % | MISSED, better |
| Gate 2 passes (60 %) | it passes | |
| Gate 3 about even | it passes | |

### What step C has to settle

- **Cycles.** The models price no miss, and CVA6 is not LRU. The pairs read time, and runtime's HPM images read L1I
  (event 1), ITLB (event 3) and DTLB (event 4).
- **Placement.** perl's relink band is 4.1 %, and gcc's is unmeasured. A pad that comes first among the input objects
  would not shift an ordered link, because lld places the ordered sections ahead of it. So the pads go where they
  precede all code in each layout:
  - Capstone: a `.text.entry` pad, which the linker script places right after `_start`;
  - Plain: a `.rodata` pad, since the text segment follows `.rodata` directly.
  - The step-2 pad sizes are used: 1,040, 2,064 and 3,088 B.
- **A held-out input.** The order is trained on train01, the input the board measures.

### Step C placement check on the twin: the pads

Each pad image is linked as its arm's was, with a pad that precedes all code: a `.text.entry` pad on Capstone, a
`.rodata` pad on Plain (1,040, 2,064 and 3,088 B). One run-ic.sh boot each, r7-F gcc footing. Every pad's outputs are
SAME as its unpadded image's (outcmp rc 0 on all 12). Capstone's pads execute within 28 instructions of their unpadded
image. Plain's move more: PLM's by up to 4.2×10⁻⁵ and PCG's by up to 1.3×10⁻⁴, beyond the 7×10⁻⁵ seen between
boots of one Plain image. Those shifts are not explained here.

| pad | LP64D | LCG | change | PLM | PCG | change | instruction ratio (gate 2) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1,040 B | 12,063,094,447 | 11,991,891,898 | −0.590 % | 10,845,835,020 | 10,807,615,073 | −0.352 % | −0.239 % |
| 2,064 B | 12,063,094,451 | 11,991,891,906 | −0.590 % | 10,846,172,885 | 10,806,919,875 | −0.362 % | −0.229 % |
| 3,088 B | 12,063,094,447 | 11,991,891,906 | −0.590 % | 10,846,005,747 | 10,806,872,252 | −0.361 % | −0.230 % |

Misses per 1,000 instructions (window):

| pad | LP64D L1I / ITLB | LCG L1I / ITLB | PLM L1I / ITLB | PCG L1I / ITLB |
|---|---|---|---|---|
| none | 6.3358 / 2.9171 | 5.9919 / 2.2046 | 3.7765 / 2.5614 | 3.6517 / 1.8764 |
| 1,040 B | 6.3236 / 3.0441 | 6.0260 / 2.0938 | 3.8641 / 2.6876 | 3.6093 / 1.8986 |
| 2,064 B | 6.3356 / 3.1084 | 5.9911 / 2.1129 | 3.8641 / 2.8573 | 3.6284 / 1.8684 |
| 3,088 B | 6.3102 / 2.8473 | 5.9923 / 2.2025 | 3.8571 / 2.6486 | 3.6135 / 1.9576 |

**Rule (b)'s gains hold at every placement.** Gate 2 passes at each pad, and LCG's L1I and ITLB stay below LP64D's at
each. On Capstone the instruction cut is the same at every placement (−0.590 %).

**perl, for the record** (makerand, pads on LP64C and LP64D, no order applied). The 16-entry ITLB model has a capacity
cliff on perl's hot text: window misses read about 0.06 per 1,000 at 12-16 hot pages (pages with at least 10⁷
executions) and about 6 at 16-17. Three of the six pads fall off it. Sweeping a synthetic shift of the unpadded
profile over one page reproduces the pads' page counts exactly. So the model's perl ITLB figure is a placement figure,
and a perl ITLB comparison needs pads. Whether silicon's ITLB has the same cliff is not established.

## Addendum 3: rule (b) on the parity compiler, LFC (pre-registered at 2d3d5d89a079)

**LFC passes all four gates, so it is a board candidate on top of LPF.**

| arm | native sha256 | instructions | vs LPF | vs LFFS | L1I (64 B) /ki | ITLB /ki | outputs |
|---|---|---:|---:|---:|---:|---:|---|
| LPF (capstone-parity-gcc) | f4177e47e7f5dfbe | 11,907,336,552 | | | 6.0969 | 3.0169 | |
| LFFS | cdc48c3ba1c3b100 | 11,902,853,281 | −0.038 % | | 6.1748 | 3.0619 | SAME |
| LFC | d8f3326d52df386b | 11,836,844,624 | **−0.592 %** | −0.555 % | **5.9436** | **2.3133** | SAME |

- **The relink is faithful:** cglink.sh without the edges reproduces LFFS's `cpugcc_r` byte for byte
  (efa3edc7af31757e).
- **The edges** come from LPF's own twin profile (order file hash 16df41b3147c8661).

### Gates

1. **Outputs SAME as LPF: held.**
2. **Instruction ratio: PASS.** (LFC/LPF) / (PCG/PLM) − 1 = **−0.243 %**, against ≤ −0.2 %. PCG/PLM are the Addendum 2
   boots (−0.350 %).
3. **No Capstone regression against LPF: PASS.**
   - L1I 5.9436/ki, against the bar of 6.1119.
   - ITLB 2.3133/ki, against the bar of 3.0177: 23.3 % below LPF.
4. **Call relaxation only, against LFFS: PASS.** ΔIN = −66,008,657 and Δ`auipc` = −66,008,678 (sppar.py, 0 decode
   mismatches), a difference of 21 instructions (1.8×10⁻⁹).

LPF's own call cut does not shrink rule (b)'s gain: LFC saves 0.555 % against its FS arm, LCG 0.554 % against its own.

### Predictions, graded

| prediction | reading | grade |
|---|---|---|
| Gates 1 and 4 hold | both hold | held |
| LFC's instructions fall 0.45-0.65 % against LPF | 0.592 % | held |
| Gate 2 passes (55 %) | −0.243 % | held |
| ITLB falls 15-30 % against LPF | 23.3 % | held |
| L1I falls against LFFS | 6.1748 → 5.9436 | held |
| Gate 3 passes (85 %) | passes | held |
| LFFS within ±0.05 % of LPF | −0.038 % | held |

### LFC's pads

Linked as LCG's pads were (`.text.entry` pads), one run-ic.sh boot each. All three are SAME as LFC (outcmp rc 0) and
execute within 40 instructions of it.

| pad | sha256 (`strip.dom`) | instructions | L1I (64 B) /ki | ITLB /ki | instruction ratio (gate 2, Plain at the same pad) |
|---|---|---:|---:|---:|---:|
| none | d8f3326d52df386b | 11,836,844,624 | 5.9436 | 2.3133 | −0.243 % |
| 1,040 B | e3a9f34cca4dd96f | 11,836,844,612 | 6.0534 | 2.0318 | −0.241 % |
| 2,064 B | 37646c73d55396d8 | 11,836,844,588 | 6.0544 | 2.1702 | −0.231 % |
| 3,088 B | 38e2f41273f87ab3 | 11,836,844,584 | 6.0576 | 2.1970 | −0.232 % |

- Gate 2 passes at every pad. Since LPF has no pads, each pad's ratio uses LPF's unpadded count; Capstone's counts move
  by at most 40 instructions with placement.
- ITLB stays 27-33 % below LPF's unpadded 3.0169 at every pad.
- L1I reads 6.05-6.06 at the pads, against 5.94 unpadded. That is above LFC's own unpadded figure, but below the gate-3
  bar of 6.1119. On this model the unpadded LFC reads lower than all three of its pads.

**The board image.** For runtime's LFC pair, lpfkit-sc/CF-SC-LFC-gtr is lpfkit-sc's CF-SC-LPF-gtr with only
`cpugcc_r_base.native` swapped to LFC: 1 of 15 overlay members differs, and 1 of 471 initramfs members. Its software
replays on the kit twin as lpfkit's gtr does: gcc PASS.
