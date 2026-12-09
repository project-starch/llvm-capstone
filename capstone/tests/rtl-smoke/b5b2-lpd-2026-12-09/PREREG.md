# lpd: the nb campaign with the virtual profile on the lp64d float ABI (runtime lane, 2026-12-09)

*Written and pushed before any boot.*

## Why

- **The deviation.** The compiler lane found that the virtual Capstone profile has been built with `-target-abi lp64`
  since 3c0eaff52899 (2026-10-14). Under lp64 it has no callee-saved FP registers. Plain natives use lp64d. This is a
  deviation against Capstone in every FP-heavy Full/Plain number.
- **The approval.** On 2026-12-09 the lead approved making lp64d the default, conditional on twin and board
  confirmation.
- **The twin census.** Lane compiler/lp64d-virtual: PREREG 2df7df0097f2, RESULTS 1d68e94efe3f.
  - nab executes 8.3 % fewer instructions, so its Full/Plain instruction ratio goes 1.140 → 1.045.
  - imagick −0.38 %.
  - gcc, lbm and perl within 0.001 %.
  - Every output is identical.

## Images

- **Rebuild rule:** every nb row's image is rebuilt by its own recipe with ONLY its native replaced by the lp64d
  build. Each overlay is checked file by file against the nb image's (`build-agp.sh`, `build-ft-x264.sh`).
  - g4mk, g2i, gtr and g1b: agpkit overlays with LP64D natives (recipe b).
  - perlbench full test: Full uses pay-kcf-agp's overlay with LP64D perl; +Spatial uses pay-kcs-1's with LP64DA perl
    (recipe a).
  - x264w: the campimg overlay with LP64DA x264 (recipe a + WORD_SIZE).
- **Natives:** compiler lane `c4/lp64d/HANDOFF-natives.txt`.
  - SDK sdk-lp64d, from compiler/lp64d-virtual a2e850722f2f (on 075cf6e6c688, the measured SDK's tree).
  - Each arm has an lp64 control that equals its measured arm byte for byte.
- **Twin replay** (`twin.sh`): all 12 PASS, each on its nb row's twin and grader.
  - The two full tests went through ft-read-gate.py: PASS, test.out d9e88cdc, equal to the campaign's.
  - x264w went through the x264w grader: PASS.

| image | sha256 | bytes |
|---|---|---|
| CF-LPD-g4mk | 68622e9809a0ba4b2d9f6b5b3e5e8ca492335636eabb2887ddb601840642c2ad | 19565064 |
| CF-LPD-g2i | 8bcdd967fd9d1ff03676f67df5068b34dc81fc1b7314d6ab91763535a857edfa | 17467912 |
| CF-LPD-gtr | c6966fe4236daf1a6ce87dbb1efdef68f0fbaff77239707f554031c3042c80a7 | 21662216 |
| CF-LPD-g1b | f822ab2bd94a67868a6f9a7096c779e11c08e20611f182c2b73fbb419d85bca5 | 19565064 |
| CF-LPD-ft | f924a90ddffcc622b5357c06584164d22c7b4db2b2f4804e54e326414d94f4b0 | 21662216 |
| CF-LPD-x264w | 5ba8d0ecbffdf4f4059a02eec78f40baff6963ce5dd12a80121fc3c787bd4b03 | 21662216 |
| CS-LPD-g4mk | 8fe2dd747c35ca32fb2b9c4f96ded36af9f668c688beca00a39db2fb5713fa30 | 19565064 |
| CS-LPD-g2i | abf7f31ad4446934ff4df019d35e84bc8be73f55117ce1dfe6acf1a46480067b | 17467912 |
| CS-LPD-gtr | 0730acfbca0da4a68e0dad232211f3bb38f7b90b241b2b52cd06154108e62efe | 21662216 |
| CS-LPD-g1b | a83334ffdd3a2835a48aeca02ebbc8298b0673e87c45adb662cb231960b3824b | 19565064 |
| CS-LPD-ft | ae7425019596dff5a639bdd1f86a6d41eea8ec08f9f89cffaf62915431c86b98 | 21662216 |
| CS-LPD-x264w | 70b98da0aef4322e77f90a5dc4ff406441b9aed49261deec3b8aea413ee4210c | 21662216 |

## Run

- **`orch-lpd.sh`.** One N=1 pass of all six boots per session: g4mk (the Tier 1), g2i, gtr, g1b, ft, x264w. It runs
  on the arm's nb seal, then flashes back.
- **Six sessions, chained per board after that board's sstchpm session:**

  | board | sessions | waits for |
  |---|---|---|
  | 1 | CF, CF | F-sstchpm |
  | 2 | CS, CS | S-sstchpm |
  | 3 | CF, CS | P-sstchpm |

- **N = 3 per arm.** Plain is unchanged (already lp64d): the nb campaign's nb-plain means are the denominator.
- **Gates:** nb-campaign graders v2 b976d2884c8c42d5, x264w e2c34cbb3ae243bc, results-ft f56047dac0156a0c and
  ft-read-gate 0886435ece7b5c44; preflight 18a42a151b49; the seal lines; the rows above.

## Reading

- **Per stage:** the mean over 3 passes, divided by the nb-plain mean. It is shown beside the nb (lp64) row, by the
  final-table rules: ratio of means, perlbench = the full test.
- **Geomean** over the paper's 8 stages.
- **Outputs** must grade PASS (the full test through ft-read-gate) on every pass.

## Predictions (written before any boot)

| stage | Full/Plain predicted (nb lp64 value) | why |
|---|---|---|
| nab | [1.03, 1.08] (1.1422) | nab's CPI was equal to Plain's, so time follows instructions |
| imagick | within −0.6…+0.2 % of nb (1.1406) | |
| gcc, lbm, xz, mcf, perlbench full test | within ±0.3 % of nb | no instruction change |
| x264 | within ±1 % of nb (1.0092) | not counted |
| **geomean, 8 stages** | **[1.142, 1.152]** (1.1595) | |

- **+Spatial:** the same pattern, geomean [1.125, 1.135] (1.1419).
- **A reading outside its band is reported as one.**

## Dry run

A stubbed dry run of one CF pass reached SESSION END on the nb campaign's CF captures (dry-run.txt): six boots READ,
ft-read-gate PASS, the x264w grader PASS, and the flash back. Its first try stopped at the gates, because the group list
was named GROUPS, which is a bash special variable (the shell's group ids). It was renamed LPD_GROUPS; orch-lpd.sh
sha16 205be7cb910f1ce4.
