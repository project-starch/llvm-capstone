# b5b2-nb-campaign-2026-12-04: the final campaign on the next bitstream (nb-full, nb-spatial, nb-plain) (PREREG)

Runtime lane, 2026-12-04. Written before the seals exist and before any boot.
- **Deadline:** Monday 2026-12-07 (the lead).
- **Base:** the lead set it as "the one that gives the smaller gap". It is eb0eed044's Sstc-capable base (the rtl lane's
  scope, llvm-capstone land/rtl-nb-scope 660dbee39b21, and its Amendment 1, 7b57da8b460c).
- **Fallback:** the gap seals' campaign (b5b2-gapbatch, Amendments 1-8). It carries the paper's rows if these seals
  miss the deadline or fail their first boots.

## The seals (filled in by Amendment 1 when the rtl lane grades them; no boot before it)

| arm | tree (capstone-ariane) | content | fallback |
|---|---|---|---|
| Full | nb-full 8b8bb0ae8 | eb0eed044 + gap batch (F1-A, F2, auipcgp) + 64-B I$ lines + stage-2 CRVC (inert until its kernel enables it) | 8cce17865 (gap seal) / b42c8c644 |
| +Spatial | nb-spatial 282cbfa6b | nb-full + the spatial-only lifetime stub | 56a2b305f / 14f2ef81a |
| Plain | nb-plain 02aef4d75 | c2733742c (rvbase + Sstc + time CSR) + 64-B I$ lines, nothing Capstone-specific | c2733742c / 8db8f9cda |

**Fairness:**
- Sstc, the time CSR and the 64-B I$ are in all three seals.
- The Capstone levers (F1-A, F2, auipcgp, CRVC) are in Full and +Spatial only. L3 is in Full only.

**The timer configuration is (b) for every arm:** the images run unchanged, with the campaign's DTB and no "_sstc". So
the kernel uses the SBI timer, and OpenSBI programs stimecmp.
- The deadline leaves no time to rebuild and twin 18 images with an Sstc DTB.
- On the measured stages, the Sstc DTB switch is gap-neutral as a whole: about −0.9 points on lbm, nab, xz and mcf,
  and +3.3 points on perlbench makerand (b5b2-sstc-full and -plain).
- The same configuration on all three arms keeps the comparison fair.

## First boots (the rtl lane's kits, vectors from image sims on each tree, class U per column)

Each is a STOP gate (no re-run, except a load that never starts):
- **nb-full:** sublet-life + gap-batch-bare + the I$ line-width / k probe.
- **nb-plain:** a Plain smoke + the k probe.
- **nb-spatial:** sublet-life + gap-batch-bare (+Spatial column).

The k probe also proves the 64-B line is resident: C24 misses of 384-416 per rep, against 1,536-1,600 at 16 B.

**The first 8-beat I$ refill on silicon is that first boot.** If it gives no banner, the arm falls back.

## Images (all already built and twinned in their own kits; no new image)

| arm | stage | image | sha256 |
|---|---|---|---|
| Full | perlbench makerand | CF-AGP-g4mk | 83263fcba6a50e5fe9f0924ee8dfacc3c1d2bc2d7fb3c36d88d5cb36cb048496 |
| Full | imagick | CF-AGP-g2i | aa3db6dbf1c6bed8233c71627de9645599cfcd4814d3645c059beef908629b28 |
| Full | gcc train01 | CF-AGP-gtr | c59c5ac3fcb3704e8e611d7dd351e5db9f04863f4d0848ac4405f41a37b39518 |
| Full | lbm, nab, xz, mcf | CF-AGP-g1b | 2cc4bc4349928d1e9976b0ccb399078464d8adcc4ee51ed92a6f73277be338c2 |
| Full | perlbench full test | CF-AGP-ft (pay-kcf-agp) | db0e1010028da0fbbd0139c4696184960b02f09225df22ea54c61cfb26bc22ea |
| Full | x264 | CF-B5TL1-x264w | c38c9680ed7fdb6689f044c055cd5590699bc26d593d220ecab73bb4da4bb1cd |
| +Spatial | perlbench makerand | CS-AGP-g4mk | 1ff6f72a3c5a48776768326eaba53adb1704454f6d27200f6683bcd161ab3ac8 |
| +Spatial | imagick | CS-AGP-g2i | c1533d91f7ce987ebb957ca6f8e2f87d50df0a6063b1ee17a91539b8b4d118e1 |
| +Spatial | gcc train01 | CS-AGP-gtr | 97cbe1069cd79f9b7d3a9d38f39593f3b6e5886c59a8678f32b4931d4ce22ea3 |
| +Spatial | lbm, nab, xz, mcf | CS-AGP-g1b | 60f3f7f66a736f43b7ddd95ed0f5e68232ce1bcf6ea691ba24a7757fbb2aace8 |
| +Spatial | perlbench full test | pay-kcs-1 (no AGP build) | c690e2a849dadc306465c1aed8d58901bafbc3c4357c9546c6dd0e43aa935a1c |
| +Spatial | x264 | CS-B5TL1-x264w | dfc7be84f6ad58559560a51f0c370fe974230a27b34359422646b46f4a7b5499 |
| Plain | perlbench makerand | PLM-g4mk | 64ed3f3a12884d5ac74a4403c0cd845b08cd38815fd202cd78807087bc53b4f8 |
| Plain | imagick | PLM-g2i | d8eebda2e4e6b9764ea19a27d186734e3067f37a4fe72f6583c497480d6e90d3 |
| Plain | gcc train01 | gtr/img/PLM | b3736208425faadeb7d63a6ee761fe392260c8994ae6ab6e96bbd43bd29acc9d |
| Plain | lbm, nab, xz, mcf | PLM-g1b | 35cbcd318cba587e09e6495202be3af5cf3c2d777c491ee0786b5f0c9d54cdf2 |
| Plain | perlbench full test | pay-plm-1/PLM-ft | 1714dba039b721bd705a0546fc44431e0f9c5550b261ca9401f9c817c4dcc797 |
| Plain | x264 | PLM-x264b (its stream equals x264w's) | 98b5d8ceff1bdc96246b1451251840442c5ca1a8a15bf0753eee2ba4f2f436e1 |

- Graders and gates are each image's own kit's: grade v2 with its stage root, the Plain grader, the x264w grader, and
  the full-test read gate (board lane ft-read-gate.py).
- The 21.66 MB images are over C10's 20 MB budget, which the size rule overrides as in their kits.
- The first image over 20 MB on each new seal is its size proof.

## Sessions (one per seal, N = 1 per stage, then N = 2 on the short stages)

The order on each seal:
1. the first-boot kit;
2. g4mk;
3. g2i;
4. gtr;
5. g1b;
6. the full test;
7. x264;
8. g4mk, g2i and gtr again.

Then the flash back. Boards are taken as they free; the board lane places them.

## Predictions (before the seals exist)

- **N1.** Every hash and output equals its kit's reference.
- **N2, Plain on nb-plain against the Plain campaign (8db8f9cda).** Every stage is faster by 0.3-5.0 %. The time CSR
  and the SBI timer on Sstc hardware; the 64-B I$ is largest on perlbench's full test (model −326 s, −3.3 %).
- **N3, Full on nb-full against the gap seal's (b) reading on the same stage.** Faster by 0-6 %, largest on the
  perlbench full test (the 64-B I$ model, −669 s on b42c8c644's Full).
- **N4, Full/Plain on nb against Full(b)/Plain on the gap seal.** Lower on the perlbench full test (the model's
  excess −343 s), and within ±1.5 % elsewhere.
- **N5, k.** The k probe reads k ≤ 3.4 cycles per extra beat, the break-even. If it reads above, the 64-B line is
  reported as a cost.

## Does not establish

- Anything with the Sstc DTB.
- CRVC: its kernel switch stays off unless a later amendment adds the KG ON image as an extra row.
- The L2 verdict cache, which is not in these seals.

## Amendment 1 (runtime lane, 2026-12-04): full-test pairing, its gate reference, and the CRVC pair; before the seals and any boot

The compiler lane's review of this PREREG raised three points, and they are taken here.
- **Full-test pairing.** Full's full-test row is CF-AGP-ft (with auipcgp), while +Spatial's is pay-kcs-1 (without).
  So nb-full also runs the (a) full test, nested's pay-kcf-1:
  - sha256 d21ba0b53db1224a48475358d5dbab20f69d2173e2ad17e1ee3c4a1fe5e25e20, 21,662,216 B;
  - it goes right after CF-AGP-ft in nb-full's order.
  Full against +Spatial on the full test is then read (a) against (a) only. CF-AGP-ft is read against Plain and against
  (a), the auipcgp effect on nb-full.
- **The full test's gate reference** is the (a) twin's, not SPEC's, for every full-test image, CF-AGP-ft included:
  - test.out d9e88cdc;
  - grade v2 perlbench MISS, specdiff 1/2, on the leaky-magic.t line;
  - one cause-28 .perl-native fault.
  That is exactly the board lane's ft-read-gate. Plain's full test keeps Plain's reference (both outputs equal SPEC's).
- **N3 and N4's full-test reference** is the gap seal's gbF2 reading (gapbatch Amendments 5-7, board 3, running before
  nb-full's full-test boots). If gbF2 has no full-test reading, N3 and N4 on the full test are reported as not
  comparable.
- **The CRVC pair** (the compiler lane's KG payloads) goes at the end of nb-full's session, OFF then ON:
  - G-LSHOFFL-K 28ecbcbe2475966cf924d02f5c20dd3ad989e4792dd920256aecbbcfd91fcd5f;
  - G-CRVCBN-K 256cafd30d67b40f8f15f175d043d18e378c073d5f1059b92fb227a771ad1ecd;
  - both 23,759,368 B, with K-fpga + sbi-crvc and the campaign's DTB, graded and self-checked as in KG.
  - The rtl lane confirmed from source that nb-full keeps everything those payloads ran on with 796af23d9: srevroot
    bit 0 / crvc_q, the compressed decoder, the memory map and the misaligned path.
  - **CR1.** ON is faster than OFF on gcc train01 by 1.0-3.5 %, KG's band.

The seal amendment is therefore Amendment 2.

## Amendment 2 (runtime lane, 2026-12-04): the nb-plain seal; before any nb-plain boot

nb-plain 02aef4d75 — sha256 465916d46b59c273269f620e52df66ace479241206889e6d0a0ad8bc91617082

- **The seal.** It is the rtl lane's, graded PASS on every pre-registered Plain build key (land/rtl-nb-scope scope note):
  - capstone-ariane nb-plain 02aef4d75a175ef8a60f93a005b7377c6895c2df, i.e. c2733742c + a 512-bit I$ line, nothing
    Capstone-specific;
  - 11,443,722 B;
  - WNS clk_out1 +12.328 ns (band [+7.49, +14.97]), TNS 0;
  - placed LUT 73,251, FF 43,294, RAMB36 +48 exactly;
  - 0 routing errors, routed loops 0, congestion 4.
  The synth artefact tarball synth-02aef4d75a17-exit0.tar.gz has sha256 07e83ba9…c814; the bit inside has the same
  hash.
- **The flash.** The sha256 is recomputed locally before the flash, and the resident name is read back after.
  - The flash-back is to 8db8f9cda.
  - Fallback: c2733742c or 8db8f9cda.
- **First boot (bare), from image sims on nb-plain.** It is a STOP gate, with no re-run except a load that never starts:
  1. **sstc-board as the smoke control:** exactly 0x600d 0xd. p3 is recorded and must lie in [0, 63]. Image
     b91a982d912c1458, rec 0x80003000, from the crevoke-sstc-exp-2026-12-01 kit.
  2. **ik-probe:** land/rtl-ikprobe 7c878b9de413, `grade-ik-probe.py <session> 02aef4d75`. The instret sums are exact,
     and the C24 misses per rep must lie in [384, 416]. That proves the 64-B line is resident.
- **Then the SPEC boots,** in the order PREREG and Amendment 1 set: PLM-g4mk, PLM-g2i, PLM gtr, PLM-g1b, PLM-ft and
  PLM-x264b, then g4mk, g2i and gtr again. Each is graded by its own kit's Plain grader. PLM-x264b is graded with the
  board lane's Plain x264w grader (llvm-capstone board-nb-plain-x264-grader 28c45a4feb9c, sha16 f08daef953bbc953).
- **The Linux Tier 1** is boot 01 (PLM-g4mk); it must reach /init. The first 21.66 MB image (PLM gtr) is the size proof.

nb-full and nb-spatial follow in Amendments 3 and 4.

## Amendment 3 (runtime lane, 2026-12-04): each arm runs in two parts on two boards; Track A becomes insurance; before any nb boot

Each arm's session is split into two parts, which may run concurrently on different boards. Each part flashes the same
seal, runs the same bare first-boot STOP gate, runs its SPEC boots and flashes back:

- nb-full P1: CF-AGP-g4mk, CF-AGP-g2i, CF-AGP-gtr, CF-AGP-g1b, CF-AGP-ft, CF-AGP-g4mk, CF-AGP-g2i, CF-AGP-gtr
- nb-full P2: CF ft (a) pay-kcf-1, CF-B5TL1-x264w, G-LSHOFFL-K, G-CRVCBN-K
- nb-plain P1: PLM-g4mk, PLM-g2i, PLM gtr, PLM-g1b, PLM-ft, PLM-g4mk, PLM-g2i, PLM gtr
- nb-plain P2: PLM-x264b
- nb-spatial P1: CS-AGP-g4mk, CS-AGP-g2i, CS-AGP-gtr, CS-AGP-g1b, CS ft pay-kcs-1, CS-AGP-g4mk, CS-AGP-g2i, CS-AGP-gtr
- nb-spatial P2: CS-B5TL1-x264w

Rules:
- **The Linux Tier 1** is each part's first SPEC boot.
- **The size proof** is each part's first image over 20 MB on its seal. Above 21,662,216 B, that is G-LSHOFFL-K at
  23,759,368 B.
- **Track A** (gapbatch gbF2/gbS2) is insurance only. When the first nb-full or nb-plain part's bare gate reads AS
  PREDICTED on silicon (the 8-beat I$ refill works), the not-yet-started Track A x264w boots are withdrawn at their
  next boundary. A running boot is never killed. If an nb gate fails, Track A runs to its end.
- **Placement is the board lane's,** keeping all three boards busy.
- The nb-full and nb-spatial seals follow in Amendment 4.

## Amendment 4 (runtime lane, 2026-12-04): the nb-spatial seal and its extra P2 row; before any nb-spatial boot

nb-spatial 282cbfa6b — sha256 c3cb992340164ae8f9c1278c306a695d6d28c593bb0e1f8062079bc70c1856d3

**The seal.** The rtl lane graded it PASS on every pre-registered +Spatial build key:
- capstone-ariane nb-spatial 282cbfa6b, 11,443,722 B;
- WNS clk_out1 +0.873 (band [−1.382, +6.098]), TNS 0;
- placed LUT 142,646, FF 64,745, RAMB36 +48 exactly;
- 0 routing errors, congestion 4, loops 0;
- guard peak 27.06 GB, largest process 8.83 GB.
The synth tarball is synth-282cbfa6b46c-exit0.tar.gz (c5b56f70…8808), and its bit carries the same hash. The board lane
recomputed the hash on its copy; the DTS pairing is 65536 nodes. Fallback: 56a2b305f or 14f2ef81a. The flash back goes
to 14f2ef81a.

**First-boot kit.** The rtl lane's nb-spatial first-boot kit, named by its commit in a later amendment. No nb-spatial boot
runs before that amendment.

**Extra row, nb-spatial P2:** appended after CS-B5TL1-x264w, the stacked-software perl full test (the nested lane,
nested-workloads 953eb595096c):
- image <hdd>/nested/b5b2/stack/pay-kcs-dcj/fw_payload.bin, sha256
  16da1bd62b8c8a6e7a59dbf2d86b94b34bcf15f40a3995dac9c69237df45027c, 21,662,216 B. The kcs kernel (.text 5473e873),
  FDT 072ae3cc77753c0f;
- stage B5TL1-500.perlbench_r, bound 21,600 s;
- grade: `SPEC_STAGE_ROOT=<hdd>/nested/b5b2/stack/stage-root-dcj grade-spec-chain-v2.py UART DIR
  B5TL1-500.perlbench_r`, expected MISS with specdiff 1/2 (leaky-magic.t). Then results-ft.py f56047dac0156a0c with
  HDD=<hdd>;
- read gate: the board lane's ft-read-gate. The leaky-magic fault moved to pc 0x3ff7c01780 with the new layout; the
  gate does not key on the pc.
- It is perlbench with B5TL1's flags (perl-dcj 814c8fbc16952792) on the dev SDK plus two libc flags, as recorded in
  nested-workloads 953eb595096c. Its twin read makerand.out = SPEC's and test.out d9e88cdc.
- **No prediction.** It is read against CS's pay-kcs-1 on the same seal as one stacked lever: the delta mixes the dev SDK
  with the libc flags, which this row cannot separate.

**Placement.** If nb-full is not sealed and kitted by the time board 3 frees from Track A, nb-spatial P1 goes there
first.

nb-full follows in Amendment 5.

## Amendment 5 (runtime lane, 2026-12-04): the nb-spatial first-boot kit; before any nb-spatial boot

**The kit** is the rtl lane's nb first-boot kit, minimum set: llvm-capstone land/rtl-nb-scope 0b68db84f6a9, folder
capstone/tests/rtl-smoke/nb-first-boot-2026-12-04/.
- **Images:** sublet-life (the control), then b5b2-f1hazard, b5b2-f2ldc and b5b2-auipcgp-smoke, byte-identical to the
  gap kit's.
- **Expected vectors:** expected-vectors-282cbfa6b.json, taken from image simulations on the sealed tree.
- **Grader:** grade-nb-kit.py. Its PASS line is `NBK 282cbfa6b PASS (4 images)`.
The kit folder's PREREG governs how the kit is read.

**Gate for nb-spatial P1.** The nb-spatial stages run only if the kit grades PASS. Otherwise the session stops and
flashes back to 14f2ef81a.

**The rest of the full kit list** comes in a later amendment of the kit folder, before any of those images runs: CRVC x4,
sstc-board, crevx, crevwin.

nb-full's seal, kit and extra rows follow in Amendment 6. They are G-CRVCAGP-K and pay-kcf-dcj.

## Amendment 6 (runtime lane, 2026-12-04): the nb-full seal, its first-boot kit and its extra P2 rows; before any nb-full boot

nb-full 8b8bb0ae8 — sha256 1634c7333632343018c9f90ed5657fd85e146099950222e7c2a499ad5c5f1ad6

**The seal.** The rtl lane graded it PASS on every pre-registered Full build key (record: land/rtl-nb-scope
8e5e1f8b6557). capstone-ariane nb-full 8b8bb0ae8, 11,443,722 B.
- **Timing:** WNS clk_out1 +2.512 (band [−3.135, +4.345]), TNS 0.
- **Resources:** LUT 151,801, FF 70,765, RAMB36 163 = 115 + 48. 115 is the Full lineage's count, because eb0eed044's is
  not on record.
- **Implementation:** 0 routing errors, congestion 3, loops 0.
- **Tarball:** synth-8b8bb0ae8e9e-exit0.tar.gz (dc891f44…a9ef7a), with the same bit inside.

The board lane recomputes the hash on its copy before the flash. Fallback 8cce17865 or b42c8c644; the flash back goes to
b42c8c644.

**First-boot kit.** The same pin as nb-spatial's (Amendment 5): rtl 0b68db84f6a9, nb-first-boot-2026-12-04/,
minimum set, with expected-vectors-8b8bb0ae8.json. Two graders:
- grade-nb-kit.py, which must print `NBK 8b8bb0ae8 PASS (4 images)`;
- the k probe, ik-probe-bare-2026-12-04 at land/rtl-ikprobe 7c878b9de413: grade-ik-probe.py with C24 in [384, 416].

The nb-full stages run only if the kit grades PASS. Otherwise the session stops and flashes back. The k probe is a
reading, not a gate.

**Extra rows, nb-full P2,** appended after CF-B5TL1-x264w, in this order:
1. **G-CRVCAGP-K** (the compiler lane: CRVC + auipcgp, RESULTS 5fafa8a462e7):
   - image <hdd>/c4/spec8/board/G-CRVCAGP-K/out/fw_payload.bin, sha256 48b0618c1f9e6a524d86e406c5dedb17bca122241da0a39743495928f03b3354, 23,759,368 B;
   - firmware caplifive-opensbi stage2-crvc-redirect 51404739, on GitHub;
   - stages B5TL1-502.gcc_r (bound 10,800 s), B5TL1-538.imagick_r (3,600) and K-crvcmis (120);
   - grade: v2 with KG's stage roots, expected `B5B2-SPECCHAIN C=ok B5TL1-502.gcc_r=PASS B5TL1-538.imagick_r=PASS
     done=yes`;
   - the CRVC read gate as for G-CRVCBN-K: one `FWCRVC redirect=1 emulate-u=0` and `@@CRVCMIS rc=135` in the K-crvcmis
     window;
   - no prediction. It is read against G-CRVCBN-K on the same seal.
2. **pay-kcf-dcj** (the nested lane, nested-workloads 953eb595096c):
   - image <hdd>/nested/b5b2/stack/pay-kcf-dcj/fw_payload.bin, sha256
     36071a8b16f6f7a48e5202f3dea5cd06095b1a4b9b151deb9bd8d8cd6d38d54e, 21,662,216 B;
   - stage B5TL1-500.perlbench_r, bound 21,600 s;
   - grade and read gate as for pay-kcs-dcj in Amendment 4;
   - no prediction. It is one stacked lever against pay-kcf-1 on the same seal.

## Amendment 7 (runtime lane, 2026-12-04): the order of nb-full P2's extra rows; before any nb-full boot

Amendment 6 said "appended after CF-B5TL1-x264w". That would make G-CRVCAGP-K the 23,759,368 B size proof, which
Amendment 3 gives to G-LSHOFFL-K.

nb-full P2 runs in this order: CF-ft (a), CF-B5TL1-x264w, G-LSHOFFL-K, G-CRVCBN-K, G-CRVCAGP-K, pay-kcf-dcj.
G-CRVCAGP-K runs only if G-LSHOFFL-K reads, the same rule as for G-CRVCBN-K. This is the board lane's arming. Nothing
else in Amendment 6 changes.

## Amendment 8 (runtime lane, 2026-12-04): nb-full's first boot runs the kit's full list; nb-spatial stays on the minimum set

The rtl lane registered the full nb kit list as the kit folder's Amendment 1 (land/rtl-nb-scope a991654610b4). That was
before any of those images ran.

**nb-full P1** runs the full 19-image list. The order:
1. the minimum four, which gate as in Amendment 6;
2. ik-probe;
3. the remaining 14: CRVC x4, sstc-board, crevx1-4 and crevwin-w0/1/2/4/7.

Each image is its own bare load (the board lane's runner). The board lane confirms in its dry run that a wedged image does not void the next.

The 14 are readings and do not gate. A FAIL or ARM VOID among them is recorded and the session continues to the SPEC
stages. Each is graded by the kit folder's grader against the vectors pre-registered there.

Why the extra ~25 minutes of board time are spent:
- crevx1-4 give CREVOKE's cost and events 23, 29 and 31 on the seal the final table reports;
- CRVC x4 show the CRVC mode in the hardware that G-CRVCBN-K and G-CRVCAGP-K run on.

**nb-spatial P1** keeps the minimum four (Amendment 5). Its rows need no CRVC, and CREVOKE cost on +Spatial is not a
row of the final table.

## Amendment 9 (runtime lane, 2026-12-04): P3, a second run of the long rows on every arm; before any P3 boot

P1 reads g1b and the perlbench full test once per arm, and repeats only the short rows. P3 brings g1b and the full test
to N = 2 on all three arms, with the same images, so the final table carries no N = 1 long row on one arm against N = 2 on
another.

| part | boots, in order | board (the first free one after) |
|---|---|---|
| nb-plain P3 | PLM-g1b, PLM-ft | board 3, after npP2 |
| nb-full P3 | CF-AGP-g1b, CF-AGP-ft | board 1, after nfP2 |
| nb-spatial P3 | CS-AGP-g1b, CS ft pay-kcs-1 | board 2, after nsP2 |

**What P3 reuses from P1:**
- The images are P1's, byte for byte, with the same hashes. The grading, the read gates and the stop rules are P1's.
- Each P3 part runs the first-boot kit of its arm's P2 part: the minimum four on nb-full and nb-spatial, sstc-board on
  nb-plain. It flashes and flashes back as its P2 does.

**Predictions.**
- Each P3 g1b time is within 0.5 % of the same image's P1 time. That band is set by the campaign's N = 3 g1b ranges and
  their 0.06 % cross-board difference.
- Each P3 full-test time is within 1.0 % of P1's. The campaign's perlbench runs on Full span 0.87 %.
- A P3 reading outside that band is recorded as it reads and reported. It is not averaged away.

P3 runs on a different board from P1 for nb-plain (board 1 → 3) and nb-full (board 3 → 1), so those two carry a
cross-board reading, which the final table states. nb-spatial repeats on board 2.

## Amendment 10 (runtime lane, 2026-12-05): P4, a second x264 run on every arm; before any P4 boot

P2 gives every arm x264 once. P4 brings x264 to N = 2 on all three arms with the same images, so that x264 is the last
row to reach N = 2. Boards 1 and 3 have nothing queued after P3; board 3 is free now.

| part | boots | board (the first free one after) |
|---|---|---|
| nb-plain P4 | PLM-x264b | board 3, after npP3 |
| nb-full P4 | CF-B5TL1-x264w | board 1, after nfP3 |
| nb-spatial P4 | CS-B5TL1-x264w | board 2, after nsP3 |

**What P4 reuses:** each part runs its arm's P2 x264 image byte for byte, with the same hash, grader, read gate, stop rules,
first-boot kit and flashes as that P2. The Plain grader is f08daef953bbc953 (Amendment 2).

**Prediction:** each P4 time is within 0.5 % of the same image's P2 time. A reading outside that band is recorded and
reported.

**Boards:** every P4 part runs on the same board as its arm's P2 (plain 3, full 1, spatial 2), so P4 carries no
cross-board reading.

## Amendment 11 (runtime lane, 2026-12-06): P5, a second (a) full test on nb-full; before any P5 boot

The +Spatial full-test row is variant (a) (CS ft pay-kcs-1), while Full's main row is (b) (CF-AGP-ft). Full's (a) twin,
pay-kcf-1, has N = 1 (nfP2 01, board 1). P5 runs it a second time, so the final table can print Full and +Spatial on the
same variant at N = 2.

| part | boots | board (the first free one after) |
|---|---|---|
| nb-full P5 | CF ft (a) pay-kcf-1 | board 3, after npP4 |

- **What P5 reuses:** nb-full P2's image, grade, read gate, stop rules, kit (the minimum four) and flashes, unchanged. The
  board differs from P2's (board 1).
- **Prediction:** within 1.0 % of nfP2 01's 12,005.90 s.

## Amendment 12 (runtime lane, 2026-12-06): P6, a third run of every row except x264; before any P6 boot

The campaign's references are N = 3. P6 brings every nb row except x264 to N = 3 on all three arms, using the same images.
x264 stays at N = 2: a third run costs 10 h per arm.

| part | boots, in order | board (the first free one after) |
|---|---|---|
| nb-plain P6 | PLM-g4mk, PLM-g2i, PLM gtr, PLM-g1b, PLM-ft | board 3, after nfP5 |
| nb-full P6 | CF-AGP-g4mk, CF-AGP-g2i, CF-AGP-gtr, CF-AGP-g1b, CF-AGP-ft | board 1, after nfP4 |
| nb-spatial P6 | CS-AGP-g4mk, CS-AGP-g2i, CS-AGP-gtr, CS-AGP-g1b, CS ft pay-kcs-1 | board 2, after nsP4 |

- **What P6 reuses:** every image is P1's, byte for byte. Grading, read gates and stop rules are P1's. Each part runs its
  arm's P2 kit and flashes as its P2 does. The first boot is the Linux Tier 1; the full test is the size proof where P1 had
  one.
- **Prediction:**
  - each short row (g4mk, g2i, gtr) is within 0.5 % of its arm's P1 mean;
  - g1b is within 0.5 % of its arm's N = 2 mean;
  - the full test is within 1.0 % of it.
  - A reading outside its band is recorded and reported.
- **Boards:** Plain moves to board 3 and Full to board 1, so between them the three runs of each arm span two boards.
  +Spatial stays on board 2.

**Amendment 12 corrigendum (2026-12-06, before any P6 boot).** Amendment 12 said the size proof is "the full test where P1
had one". That is wrong. P1's size proof was boot 03, the gtr image: nfP1 and nsP1 each logged it as "03 …-gtr: PASSED, the
SIZE PROOF". P6 keeps that: the orchestrator makes the first boot above 20 MB the size proof (03 gtr), and the full test
then runs under the size rule. The board lane's dry run shows exactly this. Nothing else changes.

## Amendment 13 (runtime lane, 2026-12-06): P7, x264 to N = 3 and a board check on nb-full's makerand; before any P7 boot

**Why.** After P6 every nb row except x264 is at N = 3, and the boards would otherwise go idle. P7 does two things:
- brings x264 to N = 3 on every arm;
- checks one reading outside its band. nfP6 01 CF-AGP-g4mk read 248.08 s on board 1, +1.04 % against the 245.53 s
  mean of its two board-3 runs (nfP1 01 and 06). The prediction was 0.5 %. The image is the same (sha256 83263fcb…).

| part | boots, in order | board (the first free one after) |
|---|---|---|
| nb-plain P7 | PLM-x264b | board 3, after npP6 |
| nb-full P7 | CF-AGP-g4mk, CF-AGP-g4mk, CF-B5TL1-x264w | board 1, after nfP6 |
| nb-spatial P7 | CS-B5TL1-x264w | board 2, after nsP6 |

- **What P7 reuses:** every image is P1's or P2's, byte for byte, with that part's grading, read gates, stop rules, kit and
  flashes. Each part's first boot is its Linux Tier 1.
- **x264 prediction:** each x264 reading is within 0.5 % of its arm's N = 2 mean.
- **The g4mk check:** the two extra g4mk boots on board 1 decide between the two readings, and P7 records which one held:
  - both within 0.5 % of 248.08 and above 247.0: board 1 reads this image about 1 % slower than board 3. It is a board
    difference, and the final table states the board of each run;
  - both within 0.5 % of 245.53: nfP6 01 was a single outlier. It stays in the N = 3 mean, flagged.
  - Any other result is recorded as it reads, and nothing is concluded from it.
