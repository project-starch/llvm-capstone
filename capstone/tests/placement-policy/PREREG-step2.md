# An equal code-placement policy, step 2: does a predictor-aligned link remove the relink sensitivity? (pre-registration, 2026-12-02)

Written before any twin or board boot of the images below. Step 1 (RESULTS.md, dev 7287e4b403bd) showed that an L1 I$
model cannot see the board's relink sensitivity:
- perlbench 11.38 s and nab 2.21 s (stage2-placement-b42);
- the model's largest spread is worth about 0.13 s.

This step tests a policy aimed at what the I$ model cannot see. Runtime asked for the kit on 2026-12-01. It runs ahead
of the fillers on the first b42c8c644 board that frees, and it decides the next re-run's policy.

## The mechanism the policy targets

b42c8c644's branch predictors, at that revision (core/frontend/bht.sv, btb.sv, the capstone config pkg):

| predictor | entries | index | period |
|---|---|---|---|
| BHT | 128 = 64 rows × 2 | vpc[7:2] | 256 B |
| BTB | 32 = 16 rows × 2 | vpc[5:2] | 64 B |

- Neither predictor is tagged (btb.sv's ANTIALIAS_BITS is declared and unused). So which branches alias depends on
  each branch's address mod 256.
- A relink that moves code by anything other than a multiple of 256 B changes the aliasing. Each of PL3-PL5's pads
  shifts addresses by 16 mod 256.
- Linker relaxation changes code with layout. PL2 resized 894 functions. So an unpoliced relink is not only a
  placement change.

## The policy

Two changes, the same for every arm:
1. **The SDK linker script** (runtime/virtual/link.ld, sha256 96709851e1d5d839, at c4/wt-traplean bfb7cd559bb1)
   changes one line, `.text : ALIGN(16) {` → `.text : ALIGN(256) SUBALIGN(256) {`.
   - Every input text section (the arm's objects, the runtime, libc, builtins) then starts on a 256 B boundary.
   - The policy script is c4/placement/policy/link.ld, sha256 06b8e1d55d08802e.
2. **`-Wl,--no-relax`** on every link.

With both, a link-order change or a pad moves every input section by a multiple of 256 B, and no function changes
size. Every instruction keeps its address mod 256, so the BHT and BTB alias the same branches. This covers placement
below 256 B only. It does not fix I$ sets (4 KiB way), D$ conflicts of moved rodata, or the TLB.

## The arms

c4/placement/relink-pol.sh relinks LSHOFFL's own objects (no recompile) through a copy of LSHOFFL's SDK whose
sdk.json names the policy script. All four board natives get the policy, and each arm repeats one perturbation from
stage2-placement-b42:

| arm | perturbation |
|---|---|
| POL0 | LSHOFFL's object order |
| POL1 | PL1's permutation (random.Random(1)) |
| POL2 | PL2's permutation (random.Random(2)) |
| POL3 | PL3's 1,040 B pad first |
| POL4 | PL4's 2,064 B pad first |
| POL5 | PL5's 3,088 B pad first |

Natives (strip.dom sha256, first 16):

| arm | perlbench_r | cpugcc_r | imagick_r | nab_r |
|---|---|---|---|---|
| POL0 | d970f10ee875d76c | 3f7b0635eb000090 | e40288f372393526 | caa6aa7d58226c31 |
| POL1 | 66c8b173a091c9b7 | 91284acf8bed6ca8 | c692fb397cff0264 | 266836982cbd70ba |
| POL2 | 670506d78e387bf6 | 615e7fbc8bb358a2 | 3ed01e7915f06ac8 | 580aeb1000fd592b |
| POL3 | 757c5be1b5c34ecc | 6dc0cc149532db35 | 5c69296eb63886bf | 5c0e6c7eeeb288fe |
| POL4 | bc8684efe9e86ba5 | 128bb33d7d79480c | 50cf20934c81f17b | 9d83eda46b0fe743 |
| POL5 | 56d63b3aa401a9aa | 7457ca5bcacc1949 | b5cbb1b51239263b | 183e7955c4f664ea |

The text grows under the policy. The text span against LSHOFFL's is +7.2 % for perlbench (1,865,584 → 2,000,136 B),
+14.9 % for nab, +8.4 % for imagick and +4.1 % for gcc.

## Gate 1, static (already run; it is the reason the kit exists)

polcheck.py, in this folder, compares the multiset of every FUNC symbol's (name, size, address mod 256) in each
native across the arms. It uses a multiset because static functions repeat names across objects (72 in perlbench).

| natives | perlbench | gcc | imagick | nab | verdict |
|---|---:|---:|---:|---:|---|
| POL0-POL5, unmatched | 0 of 2,903 | 0 of 13,044 | 0 of 2,291 | 0 of 500 | IDENTICAL |
| control: LSHOFFL and PL1-PL5, worst arm | 5,716 | 25,972 | 4,500 | 924 | DIFFER |

LSHOFFL against PL3 alone, a pad only, also reads DIFFER. A missing arm is an error (exit 2).

## Gate 2, the twin (before the board)

- **The boots:** one boot per arm, POLT0-POLT5 (c4/spec8, make.sh with STAGES = nab, gcc, imagick, perlbench, as
  PLT1-PLT5). Each runs under the QEMU lock with drive3.py at shift 1, on the PLT boots' twin.
- **The reader:** polcount.py, in this folder. It is lbcount.py's method, with the arm's own ELFs. It reproduces
  S4-LSHOFFL's recorded counts exactly: nab 7,154,811,027; gcc 21,710,898; imagick 94,485,851; perlbench
  3,094,620,533.
- **The rule:** the kit goes to the board only if, on every stage:
  - each POL arm's count equals POL0's within ±0.001 %, the band stage2-placement-b42 used. With no relaxation and
    the same objects no instruction is rewritten, but the pad arms' text is 1,280-3,328 B longer. That moves the data
    segment, and address-dependent behaviour could change a few instructions;
  - every arm's output hash set equals S4-LSHOFFL's, tick lines removed.
- **Reported beside it, with no band:** POL0's instructions against S4-LSHOFFL's, per stage. That is the policy's
  instruction cost, which no relaxation raises.
- If a stage fails, it fails for the whole kit. The kit is fixed and re-gated before any board time.

## The board session

- **One b42c8c644 board, no reflash, eight boots back to back:** S-LSHOFFL, S-POL0, S-POL1, S-POL2, S-POL3, S-POL4,
  S-POL5, S-LSHOFFL2.
  - S-LSHOFFL is stage2-placement-b42's image, fw_payload sha256 21d18193b86359a8. Its two boots give this
    session's unpoliced baseline and the boot spread.
  - A reflash, or another bitstream's boot, inside the eight voids the session.
- **Procedure as place3-b2:**
  - the smoke.dom rc=7 control decides VOID, and a VOID boot is re-run once;
  - preflight before each boot, its exit line kept;
  - the seal read back before and after.
- **The images:** c4/spec8/board/make-board.sh POLn, the S-LSHOFFL recipe with only the four natives replaced, with
  its overlay check. Each payload's sha256 and overlay-check line go
  into an amendment before the first board boot, as stage2-placement-b42's Amendment 2.
- About 28 minutes a boot, so about 3.7 h.

## The reading

- t is up1 - up0 on each stage's @@SPEC-END run line (perlbench: run 0, makerand, as stage2-placement-b42).
- **Graders:** grade-spec-chain-v2 passes every stage, and each output hash set equals S-LSHOFFL's from this
  session. A stage that fails either is UNDECIDED for that boot.
- **Policy spread** Q_s = max - min of t over S-POL0..S-POL5. **Boot spread** B_s = |t(LSHOFFL2) - t(LSHOFFL)|.
- **The drift control** is as stage2-placement-b42: imagick's val phase in all eight boots, within the two LSHOFFL
  boots' [min - q, max + q], q = 0.0005 × max + 0.02 s. If it fires, every verdict is UNDECIDED.

**The pass rule.** The policy removes the relink sensitivity on stage s if Q_s ≤ half the unpoliced spread:
- **perlbench: Q ≤ 5.69 s**, against stage2-placement-b42's P = 11.38 s;
- **nab: Q ≤ 1.10 s**, against P = 2.21 s.

The policy passes if both stages pass. gcc and imagick are reported with no rule, since placement did not resolve on
gcc and resolved on imagick by one tick.

**The cost, reported as read with no band (runtime's request):** per stage, the mean of t over S-POL0..S-POL5 against
the mean of the two S-LSHOFFL boots, in seconds and percent, beside gate 2's instruction change.

## Predictions

1. **Gate 2 holds,** with outputs equal to S4-LSHOFFL's. Counts are exactly equal for POL1 and POL2, whose text
   span is POL0's. For POL3-POL5 they are within the band, and exact equality is not predicted.
2. **If BHT/BTB aliasing is the mechanism, the policy passes,** with Q_s near this session's boot spread: perlbench
   Q ≤ 2 s, nab Q ≤ 0.5 s. If it fails, the mechanism lies above 256 B (I$ way conflicts, D$ or rodata, the TLB) or
   outside text placement, and the placement band stays the reported uncertainty.
3. **The cost:** instructions rise on every stage, since --no-relax keeps every call as an auipc+jalr pair where
   relaxation would have made it one jal. No size or direction is predicted for time.

## What this does not show

- That 256 B alignment is the cheapest sufficient policy: 64 B covers only the BTB, and coarser periods were not
  tried.
- Anything on lbm, mcf, xz or x264.
- Whether one placement can be equal ACROSS arms with different code. This tests sensitivity to relinking within an
  arm, the quantity the placement band reports.

## Amendment 1 (2026-12-02, before any twin or board reading of the POL arms): the board images

Built by c4/spec8/board/make-board.sh POL0..POL5. Each S overlay check reads: 574 files equal to source, 4 natives
equal to the arm, 0 mismatches. Each payload is 25,856,520 B, S-LSHOFFL's size on this seal, keep=y,
fast-path-refs=2. The script also built an x264 X-POLn image from each arm, which this test does not use.

| image | fw_payload.bin sha256 |
|---|---|
| S-LSHOFFL | 21d18193b86359a8 (stage2-placement-b42's) |
| S-POL0 | 7df701c0390448a6e63f494a7401893a314dfd75ac3e1cae8f3c8586e273afa6 |
| S-POL1 | 1ecd5b34608cc5c038fd2fbea3c6c1360acba5b4b5087f8d8833fb74eca6ad77 |
| S-POL2 | 1c8f2549a879e2622f880db33ea201527159753dffc4c9d567436c3419514aac |
| S-POL3 | 8e1787109b752572db9bd197c3f9488757af4d06805c6efeedff1d9c1f0d0ed6 |
| S-POL4 | baf6749462ba91468dfcc4940df45b73c854f3cc0622607128c4a0863ca84983 |
| S-POL5 | 8d067406c2dd5af3c01a0fac6a32976b10164a28ae4cce6a4440b3997c73269c |

Gate 2's twin boots started at 2026-12-01 17:29Z (c4/spec8/pol-after.sh, qemu 457477d73dde1a2d). The kit goes to the
board lane only after they read.

## Amendment 2 (2026-12-01 20:49Z, after gate 2's twin boots and before any board boot): gate 2 FAILS on gcc

The kit does not go to the board as built. By the rule above, gcc's failure fails the whole kit, and the kit is fixed
and re-gated (Amendment 3).

### The twin boots

c4/spec8/POLT0..POLT5, run by c4/spec8/pol-after.sh from 17:29Z (qemu 457477d73dde1a2d):
- every boot: rc 0, 4/4 stages ended, none cut;
- each boot's only sublet fault is the known `.perl-native` cause=28 at address 0x3ff7bfff78. It comes in perlbench's
  test.pl command, outside the makerand window. Its pc is 0x3ff7c023d0 in all six boots, and its ra moves with the
  layout.

### The reading

From polgate2.py (this folder), against POL0. The ±0.001 % band is, in instructions: nab 71,778, gcc 218, imagick 951,
perlbench 31,231.

| arm | nab | gcc | imagick | perlbench | outputs |
|---|---:|---:|---:|---:|---|
| POL0 | 7,177,879,402 | 21,824,918 | 95,133,566 | 3,123,175,626 | equal to S4-LSHOFFL's |
| POL1 | -28 | **+3,915 (+0.018 %)** | -395 | +196 | equal |
| POL2 | -311 | **-228 (-0.00104 %)** | -455 | -484 | equal |
| POL3 | +4 | +4 | +87 | 0 | equal |
| POL4 | 0 | 0 | 0 | 0 | equal |
| POL5 | 0 | 0 | +90 | 0 | equal |
| verdict | PASS | **FAIL** | PASS | PASS | |

POL2 misses the gcc band by 10 instructions. The band is not widened.

### Predictions graded

- **Outputs equal to S4-LSHOFFL's: HOLDS,** on every stage of every arm.
- **Exact counts for POL1 and POL2: REFUTED, on every stage.** On nab, imagick and perlbench the band holds anyway; on
  gcc it does not.
- **POL3-POL5 within the band: HOLDS.** They are exact on perlbench and on POL4 throughout.

### Facts beside it, not attributed

- **gcc's sections** (llvm-readelf -S, cpugcc_r.full):
  - In POL3-POL5, .data and .bss start at POL0's addresses with POL0's sizes. Their .rodata starts later by the pad.
  - In POL1 and POL2, .data and .bss also start at POL0's addresses, 0x96b000 and 0xa37040 (POL0) / 0xa37050, but
    their sizes differ (.data 0xcc050 against 0xcc040; .bss 0x20fa70 and 0x20fa40 against 0x20fa80). .rodata is
    0x103400 and 0x103420 against 0x103430.
  - So the permutation reorders the objects' data, and the pads do not.
- **A candidate from the runtime lane, not tested:** gcc's work depends on data addresses (pointer-keyed hash tables,
  orderings on pointer values). The text policy does not reach those addresses.
- **nab's POL1 and POL2 deltas, -28 and -311,** are the numbers stage2-placement-b42 read for unpoliced PL1 and PL2.
  Those were against S4-LSHOFFL, and they are recorded as read.
- **Unpoliced, PL1 read +3,841,211 on perlbench** (stage2-placement-b42 Amendment 3). Policied, POL1 reads +196.

### The cost (no band)

POL0 against S4-LSHOFFL, in instructions:

| stage | S4-LSHOFFL | POL0 | change |
|---|---:|---:|---:|
| nab | 7,154,811,027 | 7,177,879,402 | +23,068,375 (+0.32 %) |
| gcc | 21,710,898 | 21,824,918 | +114,020 (+0.53 %) |
| imagick | 94,485,851 | 95,133,566 | +647,715 (+0.69 %) |
| perlbench | 3,094,620,533 | 3,123,175,626 | +28,555,093 (+0.92 %) |

Prediction 3, that instructions rise on every stage: HOLDS.

## Amendment 3 (2026-12-01 21:00Z, before the re-gate reads and before any board boot): the fix and the re-gate

Agreed with the runtime lane. **gcc becomes one binary in all six images: POL0's policied cpugcc_r** (strip.dom
3f7b0635eb000090).
- **Why gcc:** it had no pass rule, and the runtime lane's request named perlbench and nab.
- **What it costs the reading:**
  - gcc's Q is now a spread over six boots of one binary, so it reads boot noise and is reported as such.
  - The cost reading for gcc (POL0 against LSHOFFL) is unchanged.
- **Unchanged:**
  - POL1 and POL2 stay in the session, because the permutation arms are the test.
  - nab, imagick and perlbench keep each arm's own natives.
  - The pass rule, the board procedure, the reading and the predictions.

**The arms:** perf/cclever/arms/POLG1..POLG5 are POL1..POL5's exes with cpugcc_r.full and cpugcc_r.strip.dom copied
from POL0. A cmp of every file shows that each POLGn differs from POLn only in those two files, and from POL0 only in the
nab, imagick and perlbench files. The images are S-POLG1..S-POLG5, built by c4/spec8/board/make-board.sh POLGn. S-POL0
is unchanged.

**The re-gate:**
- **The boots:** five gcc-only twin boots, c4/spec8/POLGT1..POLGT5, built by make.sh with STAGES=502.gcc_r and run by
  c4/spec8/polg-after.sh, as pol-after.sh ran POLT0..POLT5. Each boot's native is 3f7b0635eb000090 (images.sha).
- **The reader:** polgate2.py with POLGATE_STAGES=502.gcc_r, against POL0 (POLT0) and S4-LSHOFFL's outputs.
  - Its controls, run before the re-gate boots read: POLT1 makes it FAIL (+3,915); POLT4 and POLT5 make it PASS.
- **The rule:** gcc's count within ±0.001 % of POLT0's 21,824,918, with outputs equal, on all five. The nab, imagick
  and perlbench natives are the ones that passed gate 2, so those stages are not re-booted.
- **Prediction:** all five read exactly 21,824,918.
- **Before the first board boot,** the payload hashes and overlay-check lines go into a further amendment.

## Amendment 4 (2026-12-01 20:55Z, after the re-gate and before any board boot): the re-gate PASSES; the board kit

**Disclosure on timing:**
- Amendment 3 was committed at 20:49:51Z.
- The gcc-only boots took about 30 s each and ran from 20:47:23Z, so POLGT1-POLGT4 had ended before that commit and
  POLGT5 at 20:50:00Z.
- None of them was read before the commit. Amendment 3's rule, reader and controls are as committed (aa8b87cf9f0b).

### The re-gate

c4/spec8/POLGT1..POLGT5, run by polg-after.sh:
- every boot: rc 0, 1/1 stage ended, none cut, no sublet fault;
- each boot's native is 3f7b0635eb000090.

polgate2.py with POLGATE_STAGES=502.gcc_r, against POLT0 and S4-LSHOFFL's outputs:

| boot | gcc instructions | against POLT0 | outputs |
|---|---:|---:|---|
| POLT0 | 21,824,918 | 0 | equal |
| POLGT1 | 21,824,918 | 0 | equal |
| POLGT2 | 21,824,918 | 0 | equal |
| POLGT3 | 21,824,918 | 0 | equal |
| POLGT4 | 21,824,918 | 0 | equal |
| POLGT5 | 21,824,922 | +4 | equal |

**Gate 2 PASSES**:
- gcc on the POLG arms;
- nab, imagick and perlbench on POL1-POL5's natives (Amendment 2), which the POLG images carry unchanged.

**The prediction (all five exactly 21,824,918) is REFUTED for POLGT5** by 4 instructions, on a binary identical to
POLT0's. POLT3 read the same +4 on gcc in Amendment 2. So one binary's twin count varies by 4 instructions between boots,
and this is recorded rather than attributed.

### The board images

Built by c4/spec8/board/make-board.sh POLGn. Each S overlay check reads 574 files equal to source, 4 natives equal to
the arm, 0 mismatches. Each payload is 25,856,520 B, keep=y, fast-path-refs=2.

The natives in each overlay (sha256 first 16, read from the overlay):

| image | cpugcc_r | nab_r | perlbench_r | imagick_r |
|---|---|---|---|---|
| S-POL0 | 3f7b0635eb000090 | caa6aa7d58226c31 | d970f10ee875d76c | e40288f372393526 |
| S-POLG1 | 3f7b0635eb000090 | 266836982cbd70ba | 66c8b173a091c9b7 | c692fb397cff0264 |
| S-POLG2 | 3f7b0635eb000090 | 580aeb1000fd592b | 670506d78e387bf6 | 3ed01e7915f06ac8 |
| S-POLG3 | 3f7b0635eb000090 | 5c0e6c7eeeb288fe | 757c5be1b5c34ecc | 5c69296eb63886bf |
| S-POLG4 | 3f7b0635eb000090 | 9d83eda46b0fe743 | bc8684efe9e86ba5 | 50cf20934c81f17b |
| S-POLG5 | 3f7b0635eb000090 | 183e7955c4f664ea | 56d63b3aa401a9aa | b5cbb1b51239263b |

**The session's boot list, in order, on one b42c8c644 board with no reflash:**

| boot | image | fw_payload.bin sha256 |
|---|---|---|
| 1 LSHOFFL | S-LSHOFFL | 21d18193b86359a88047d30036c0ef01407fa4c0805b2e794d2a7f781040c2cb |
| 2 POL0 | S-POL0 | 7df701c0390448a6e63f494a7401893a314dfd75ac3e1cae8f3c8586e273afa6 |
| 3 POL1 | S-POLG1 | 890ed175af860abe5587cc47515075c7677fa93f3fa4bae74fa3ddf0e36741d9 |
| 4 POL2 | S-POLG2 | f945c441d22df25740b7cc2ba20b716ff95b0f315f39a0f1fa2962ca87be6b11 |
| 5 POL3 | S-POLG3 | 691c7e3a8f27eba056a2530fb721c057595e6e8d786633b98e9d50b85f29dceb |
| 6 POL4 | S-POLG4 | 555a0842c3b45c4db3f4cc73ed560f722b13248112e13ad8b207af03dccae32e |
| 7 POL5 | S-POLG5 | c0b6108189292149c13958885ded2b5dfa892a79f665fb3130024abe53ebd576 |
| 8 LSHOFFL2 | S-LSHOFFL | 21d18193b86359a88047d30036c0ef01407fa4c0805b2e794d2a7f781040c2cb |

- Amendment 1's S-POL1..S-POL5 payloads are superseded and do not boot.
- Q_s is taken over boots 2-7, and B_s and the drift window come from boots 1 and 8.
- **gcc's Q reads six boots of one binary,** so it is reported as boot noise beside gcc's B_s (Amendment 3).
- The pass rule (perlbench Q ≤ 5.69 s, nab Q ≤ 1.10 s), the procedure and the reading are unchanged.
