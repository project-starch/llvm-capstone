# b5b2-gapbatch-2026-12-03: the RTL gap batch (F1-A, F2, auipcgp) on silicon, with auipcgp's compiled twins (PREREG)

Runtime lane, 2026-12-03. Written before the seals exist and before any boot. These are levers 1a, 1b and 7 of the
2026-12-03 performance audit ("делай всё").

## The seals (filled in by Amendment 1 when the rtl lane grades them)

The rtl lane's batch, pre-registered at llvm-capstone land/rtl-gap-batch 20f3497bd8b3 (plans/2026-12-03-gap-batch.md):
- **Full:** capstone-ariane gap-batch 8cce17865 = b42c8c644 + F1-A + F2 + auipcgp decode.
- **+Spatial:** gap-batch-spatial 56a2b305f = the same change content on 14f2ef81a.

What each change does:
- **F1-A:** a FLU op no longer claims its rs1. In sim, a same-rs1 reader reads as the integer twin: optab +1.63 → 0
  cycles per op, and the ld-through-rs1 pair +2.25 → 0.
- **F2:** an LDC frees the load unit like a load.
- **auipcgp:** the decode only. It changes nothing for code that does not use it.
- 95-test sweep: on and off identical in status, every printed value and the full RVFI trace (03a39d99073c).

**Amendment 1 will give each seal's name, sha256, WNS and the gate's keys.** No boot on a seal before that amendment
is pushed, and every flash follows the board-run procedure.

## Images

**(a), unchanged campaign images.** Their hashes equal the campaign's (SHA256SUMS.camp; CF-g1b matches
592d6e9bef95d83c…, as cited in campaign Amendment 3):

| image | sha256 | bytes |
|---|---|---|
| CF-B5TL1-g4mk | e82d42ebe558cb18ba37eb63983fda8dc1b59902712dbdddb5d7a219244ec9ef | 19,565,064 |
| CS-B5TL1-g4mk | 323afc81e43818b189b7870fe723ba57ed157b2ec7e141e16324a7bfc3df47b5 | 19,565,064 |
| CF-B5TL1-g1b | 592d6e9bef95d83c51408fe739fb4a70b629dd2b1cf47525a388871360ed2f2b | 19,565,064 |
| CS-B5TL1-g1b | 9aa435b45cafab29a1842145c5038c1dd0c796b9e76ea01bb09a9bca871486d7 | 19,565,064 |
| CF-B5TL1-g2i | a7056375868e93af67f482ef1473f67902e6d4591854d2e1392c5537a2b0caa9 | 17,467,912 |
| CS-B5TL1-g2i | d4f6eca29a5cf00c2b12853067e9013307c8e042e3d6d2c404f1edcc70ffefba | 17,467,912 |
| CF-gtr (gcc train01, the train kit's gtr/img/CF) | 4db7ede22d62e5b51f28720453de35514ef4b5cd9f9ad54e5fb2f1eb291a41cd | 21,662,216 |
| CS-gtr | 90c0edeacde433a3a7cddbc1ed8a90146ff3fae42c3d85987ec2c982f3b0634a | 21,662,216 |

**(b), the same stages compiled with auipcgp** (the compiler lane's c4/agpkit, build.sh). Each campaign overlay is
copied, and only bin/native is replaced by arm B5TL1D1G. The compile is B5TL1's flags plus
`-Xclang -target-feature -Xclang +cap-auipcgp`, by dev's compiler (clang 256ba50b8238; llvm-c9 has no auipcgp).
- Identity arm B5TL1D1, dev's compiler without auipcgp: 10 of 11 executables are byte-identical to B5TL1.
- cpugcc_r differs only by its embedded version string (.rodata placement) and C-57's recorded reorder of three loads
  in mcf.o. Both are attributed in tests/measured-codegen-default check 1.
- So (b) − (a) is auipcgp everywhere, plus those two in gcc.

| image | sha256 | bytes |
|---|---|---|
| CF-AGP-g4mk | 83263fcba6a50e5fe9f0924ee8dfacc3c1d2bc2d7fb3c36d88d5cb36cb048496 | 19,565,064 |
| CS-AGP-g4mk | 1ff6f72a3c5a48776768326eaba53adb1704454f6d27200f6683bcd161ab3ac8 | 19,565,064 |
| CF-AGP-g1b | 2cc4bc4349928d1e9976b0ccb399078464d8adcc4ee51ed92a6f73277be338c2 | 19,565,064 |
| CS-AGP-g1b | 60f3f7f66a736f43b7ddd95ed0f5e68232ce1bcf6ea691ba24a7757fbb2aace8 | 19,565,064 |
| CF-AGP-g2i | aa3db6dbf1c6bed8233c71627de9645599cfcd4814d3645c059beef908629b28 | 17,467,912 |
| CS-AGP-g2i | c1533d91f7ce987ebb957ca6f8e2f87d50df0a6063b1ee17a91539b8b4d118e1 | 17,467,912 |
| CF-AGP-gtr | c59c5ac3fcb3704e8e611d7dd351e5db9f04863f4d0848ac4405f41a37b39518 | 21,662,216 |
| CS-AGP-gtr | 97cbe1069cd79f9b7d3a9d38f39593f3b6e5886c59a8678f32b4931d4ce22ea3 | 21,662,216 |

The (b) images boot only after their twin replay reads EQUAL on every stage's SPEC-HASH set against the campaign's
twin of the same group (compare.py, the compiler lane; the amendment that admits them cites it). A (b) image whose
twin reads DIFFERS is out.

## Sessions

One per seal, on one board, with every pair on the same board and seal:
- **short groups,** in the order (a) g4mk, (b) g4mk, (a) g2i, (b) g2i, then the same four again;
- **long groups,** (a) g1b, (b) g1b, (a) gtr, (b) gtr.
- The +Spatial session repeats the order with the CS and CS-AGP images.
- If the (b) images are not yet admitted when a seal is ready, its (a) boots run first, alone, and the (b) boots join
  the next free slot on the same seal and board.
- Boot 01 on each seal is its Tier 1: it must reach /init. On failure, one re-run, then STOP and flash back.
- Bounds, gates and graders are the campaign's: grade v2, SPEC_STAGE_ROOT per group as the campaign sets it, and
  g4mkroot for g4mk. The gtr images use the train kit's root.
- Every flash is sealed, its sha256 checked before the flash and the name read back after it. The known-good seal
  (b42c8c644, or 14f2ef81a for +Spatial) is restored at each session's end.

## Predictions (written before the seals and before any boot)

Every output hash equals the campaign's, or the train kit's twin for gtr. An unequal hash voids that row and is
reported as a defect of the batch.

**H1, the hardware levers: (a) on the new seal against the campaign mean of the same image on b42c8c644 / 14f2ef81a.**
The reference is the same board where the campaign has one. Otherwise it is the cross-board reference, with the
campaign's measured board offset (0.06-0.9 %) stated beside it.
- g4mk (perlbench makerand) is faster by 1.5-4.0 %. That is the compiler lane's F1 ceiling of 2.7-3.7 % (F1 census
  RESULTS-trainft, 25 MHz), plus F2.
- nab is faster by 0.5-2.0 % (F1 ceiling 1.1-1.6 %).
- imagick, lbm, xz and mcf are faster by 0-1.5 %.
- **No stage is slower by more than 0.3 %.** A slower stage is reported, not explained away.

**H2, auipcgp: (b) against (a) on the same seal and board.**
- perlbench makerand faster by 0.5-2.5 % (P1's AGP2 prior: 2.14 % fewer instructions).
- gcc train01 faster by 0.3-1.5 % (prior: 1.36 % fewer instructions).
- Every other stage within ±0.3 %.

**H3, the +Spatial session reads H1 and H2 in the same direction.** The bands are not tightened for it.

## Does not establish

- The gap at the paper's footing on its own. The Plain arm does not run here; Full/Plain from these rows uses the
  Plain campaign's means, cross-session.
- x264 and gcc test. gcc is read on train01 only, as the lead directed.
- The +Spatial arm's software, which is the same as Full's.
