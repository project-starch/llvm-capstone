# b5b2-train-opt-2026-12-15: SPEC CPU2017 train on the Optimized configuration (runtime lane, PREREG)

Written before any board boot it names. The lead (2026-12-15): measure everything on SPEC train on the Optimized
configuration before anything else gets boards. Same configuration as the paper's Fig. 8 rows (b5b2-vkc-2026-12-10):
Full = vc4k e4040462f, +Spatial = nb-spatial 282cbfa6b, Plain = nb-plain 02aef4d75; the LPF natives (perl: the full-test
row's natives, CF LPF ba409ffa on kcf, CS LPFA d54f04eb on kcs; x264: x264w); timer (c) DTBs (CF/CS daf7b7ffffc3afd2,
Plain 270d7732324042ec); FW_FAST_RDTIME=y. Only the stages change, to SPEC's train inputs.

**N.** One run per arm and stage first (N = 1), three arms. Whether N rises to 3 is the lead's call; repeats are added by
amendment, each before its boots. gcc is train01, already at N = 3 per arm on this configuration (b5b2-vkc final), and is
not rerun here.

## Images

One payload per stage. CF and CS: the compiler lane's lpftrain (trainlb's Dec-1 CF overlay with only the native and
stages.bound changed, every other file asserted equal; lpftrain/PAYLOADS.txt). PLM: plaintrain (make-plain-train.py:
trainlb's PLM overlay with only stages.bound changed; build-plain-train.sh). Cross-check: after the B5TL1-/PLM- rename a
PLM overlay differs from its CF overlay only in the native, the smoke files and init's one control line.

| image | fw_payload.bin sha256 | bytes |
|---|---|---|
| CF-500.perlbench_r-train-native | cfda9a966ebb439ce1657f0913602eb6ca7c5d39ec9355a4104c070013829ffe | 21,662,216 |
| CF-505.mcf_r-train-native | d4fb0e2ebaf1ad9b5269d419e32d16991e0757ca02b371b0c07564650ff82bfb | 17,467,912 |
| CF-519.lbm_r-train-native | 4ba2cbc12736c27d49ebbd591fe24c90cbc7c15c3244213550b1890324cb288d | 17,467,912 |
| CF-525.x264_r-train-native | fa29fd2d7d885bb8277f31b3be7ace108aaeb1d51de16ded0f27040b212f56d6 | 23,759,368 |
| CF-538.imagick_r-train-native | 7f5550ba6bc07c0308b907ff6ada4de1e01740f2acad614b71fd9c3b6a8be201 | 17,467,912 |
| CF-544.nab_r-train-native | 88233632bef689cd377f3bac81d55e77ee59b34ec9327d9cff4ceb22a8ee52fe | 17,467,912 |
| CF-557.xz_r-train-c0-native | 00d0f4bdf668fd498a0f208f9454402381ffbefa7de6a477b8d948f2a88e8443 | 25,856,520 |
| CF-557.xz_r-train-c1-native | 4d93087ec4256f8ec5930690915db75831c9dcd5c1504b79f04442bae15869bc | 32,147,976 |
| CS-500.perlbench_r-train-native | c19d780968fea49276d3daa85aaecf7678a5a20ebfc4a573d33ed44e540101c2 | 21,662,216 |
| CS-505.mcf_r-train-native | 0115eb039964bfc429d0a41f2a7d41727c00170f051aa8074bbfd86eecf556f9 | 17,467,912 |
| CS-519.lbm_r-train-native | 53092473f8a9f1f7b73994e74dcf80bad876a101a4decc9d40bd210470e73bc5 | 17,467,912 |
| CS-525.x264_r-train-native | 79d0473606fc648874484d07a9cdd2a1490c391a6e2f1767994bc311a7ac26e4 | 23,759,368 |
| CS-538.imagick_r-train-native | 2e75b7f39a73ad816a1bbddf828ec8b1304974bae674c7ed30520a48136d7dc5 | 17,467,912 |
| CS-544.nab_r-train-native | 34b233279988323954c4f46e5d8d1fab8155a7dd05bc7244dd02df38e3e35ebb | 17,467,912 |
| CS-557.xz_r-train-c0-native | 02e1cf91d085d06c9d526b559a6300c2026283b50ac4c8580e06aecc748e4cd6 | 25,856,520 |
| CS-557.xz_r-train-c1-native | 89f0039f02c6e6f45ed8553aff145e50a9ae63bd874a967bbde0efcebfb31032 | 32,147,976 |
| PLM-500.perlbench_r-train-native | 5707e841f47e83b19ff2c65be3bc97db86f9225001b0bc3bfd97c54cc05a0eb5 | 21,661,704 |
| PLM-505.mcf_r-train-native | 4b205711ef7101a9f2aa8b37cfb1ad459ef20cee5a5a4aa878b291a812f804dc | 17,467,400 |
| PLM-519.lbm_r-train-native | 62bb94d83bfb7d55eab70cbddeda7822436af2a15fc8653c034edfe38ca7773c | 17,467,400 |
| PLM-525.x264_r-train-native | 122a20a86c5ff256e217a1c49e9cecb4b6181326898eea05f7c3893b12f9305f | 23,758,856 |
| PLM-538.imagick_r-train-native | b0eb96b936123329a43e17d8c969edebe3916970df68a259c623c229d2453621 | 17,467,400 |
| PLM-544.nab_r-train-native | e3358ac739e379cb7395883985d8898adbb36d97d926e1dafa9697a8cc17e341 | 17,467,400 |
| PLM-557.xz_r-train-c0-native | 0cc77bff1081757db694a9b2620de0b6fc3948b0a2269a2e3280eda2d1a7140e | 25,856,008 |
| PLM-557.xz_r-train-c1-native | 00cbd5e764a10f8ea2520abf960597a2e7989f563df38854cec33235e5ac37b0 | 32,147,464 |

- **Bounds** (stages.bound inside each payload, the same on all three arms; about 2.5x P1's measured train time): perlbench
  135,000 s, mcf 140,000, lbm 70,000, x264 108,000, imagick 100,000, nab 150,000, xz c0 40,000, xz c1 30,000. The session
  bound is the payload's own + 1,800 s (train-bound.py reads it from the payload's overlay.cpio).
- **xz c1** is one command whose input (IMG_2560.cr2.xz, 15.7 MB, already compressed) puts its payload over the
  26,000,000 B cap on every arm (CF/CS 32,147,976, PLM 32,147,464). It runs only through the board lane's external-initrd
  route (run-one-j, a second JTAG load at 0x98000000, initrdmem= in a derived DTB, spec.sh's @@INITRD gate), after that
  route's own twin and board probes pass; registered by amendment then. If the route is not proven, xz's train row is
  reported as not measurable at its size, never as c0 alone.

## Twins (before any board boot of that image)

CF and CS by the compiler lane (962M, rc, grade-spec-chain-v2 against trainlb/stage-root, @@MEM-PEAK from a twin-only
copy whose run.sh differs only by the probe lines); PLM by twin-plain-train.py (962M, rc, grade-spec-chain-v2-plain, and
the console's OOM/kill lines). A stage boots on the board only after its twin of the same arm ran to rc 0 with every
output PASS. Known risk: mcf and xz c0 were OOM-killed at 962M on the Dec-1 twin (heap mapping reuse keeps freed mappings
resident, nested 2a5b45f627b7); P1's Plain xz c0 did not fit 1 GiB. A stage whose twin is killed for memory does not
boot; a configuration change (reuse off or capped, on both arms alike, the lead's rule) is the lead's call and goes by
amendment.

## Board runs

orch-train.sh (orch-vkc2.sh with the train groups and images; gates, flashes, readbacks, the timer (c) console line,
C=ok, VOID and Tier 1 rules unchanged), per-boot chain run-one-j-rt.sh (the busy holder lives as long as the run). One
stage per boot. A boot is READ only with done=yes and every output PASS. Sessions, boards and order by amendment, each
before its boots; edu lane requests take a board first (the lead), so a session not yet booted yields.

## Reading

- Per stage and arm: the run time of the stage's commands as the grader reports it (run0). Full/Plain, +Spatial/Plain,
  Full/+Spatial per stage; xz's row is c0 + c1 summed per arm, or not reported (above).
- The geomean over the paper's eight stages: perlbench, gcc (train01, b5b2-vkc final), mcf, lbm, x264, imagick, nab, xz.
- **Predictions** (Full/Plain and +Spatial/Plain): each stage within ±0.10 of its Optimized test-input ratio (b5b2-vkc
  final: perlbench 1.259 / 1.247 (full test), mcf 1.289 / 1.271, lbm 1.031 / 1.031, x264 0.999 / 0.999, imagick 1.131 /
  1.131, nab 1.036 / 1.035, xz 1.029 / 1.029); Full/+Spatial in [0.99, 1.05] on every stage; every output PASS; no fault.
  A ratio outside its band is checked (outputs, kernel time, peak memory against the twin) before it is reported.
- **Not established by this kit:** N > 1 (unless amended); anything about the own-allocator ports on train.

## Amendment 1 (runtime lane, 2026-12-15, before its boots): lbm on all three arms, one board each

lbm's twin ran to rc 0 with its output PASS and no OOM line on every arm, each on the payload registered above (the
console's "bound 70000s" names the rebuilt overlay): CF trapk/run-lpt-CF-519.lbm_r-train-native (regraded by this lane),
CS trapk/run-lpt-CS-519.lbm_r-train-native, PLM plaintrain/twin/PLM-519.lbm_r-train-native (graded by this lane, PASS).
Sessions (orch-train.sh, chain run-one-j-rt.sh a1f0498e18b51242, group lbm):
- TF-lbm: board 2, Full on vc4k (resident since 05:43Z), fallback 14f2ef81a;
- TP-lbm: board 3, Plain on nb-plain 02aef4d75, fallback 8db8f9cda;
- TS-lbm: board 1, +Spatial on nb-spatial 282cbfa6b, fallback b42c8c644 (board 1 takes the shortest rows, for the edu lane).
Prediction: rc 0, PASS on every arm; Full/Plain and +Spatial/Plain in [0.93, 1.13] (test 1.031 ± 0.10); Full/+Spatial in
[0.99, 1.05]. A pair read on different boards is compared with the test campaign's board spread (≤ 0.10 %).

## Amendment 2 (runtime lane, 2026-12-16, before its boots): lbm read; imagick, nab, xz c1 and perlbench on all three arms

**lbm (Amendment 1) read**, every output PASS, Tier 1 C=ok, readbacks named each seal: Full 13,164.57 s (board 2), +Spatial
13,165.60 s (board 1), Plain 12,806.74 s (board 3): Full/Plain 1.0279, +Spatial/Plain 1.0280, Full/+Spatial 0.9999, all
inside the predicted bands.

**Twins.** imagick, nab and perlbench: CF and CS by the compiler lane (lpftrain/twin, 962M; nab re-run on twin4 after the
shared runner's 7,200 s cut), PLM by this lane (plaintrain/twin-grade): rc 0, every output PASS, no OOM line, on all three
arms. xz c1 rides the board lane's external-initrd route (board/b5b2-initrd PREREG 888427e74bed, probe read AS PREDICTED,
results a0942f400b2e): split twins CF, CS and PLM PASS with byte-identical outputs, equal to the compiler lane's unsplit
CF/CS twins. Its payloads (one input file moved to the initrd; initrd loaded at 0x98000000, DTB with initrdmem):

| image | fw_payload.bin sha256 | bytes |
|---|---|---|
| CF-557.xz_r-train-c1-native-ir | 880c40cfb02a9b65df75c79eb02920741c0a90ae60d5a8626d87d4052df4c8fd | 17,467,912 |
| CS-557.xz_r-train-c1-native-ir | 89066585e83521cfa748f3eedef44babb81252e5fc9bd4bc0dcf3f03433ed3df | 17,467,912 |
| PLM-557.xz_r-train-c1-native-ir | 245284b530ff19a366e027e33f08ea6a17b0ddeac708144e8d639246e07d986a | 17,467,400 |

DTB16 467c5c934e1b8d14 (CF, CS), be09f0a356e2ac4f (PLM); initrd 78ad2a9cb82615c0 (CF, CS), db7482d6c8d5ae67 (PLM), each in
the INITRD file beside its payload. orch-train2.sh (orch-train.sh with these paths and DTB16s, the INITRD prefix stripped;
its stubbed dry run is in dry-run-xzc1.txt) runs every session from here.

**Not registered: mcf and xz c0.** Both are OOM-killed at 962M on CF and CS with heap mapping reuse on; PLM mcf passes,
PLM xz c0 is killed (920 MB anon). With reuse off (twin-only diagnostic) CF mcf passes at 912 MB used and CF xz c0 at
932 MB. The configuration for those rows is the lead's call (asked 2026-12-15) and comes by amendment.

**Sessions** (orch-train2.sh, chain run-one-j-rt.sh a1f0498e18b51242), one per board, one arm per board as in Amendment 1,
groups in this order: imagick, nab, xzc1, perl.
- board 2: Full (vc4k), fallback 14f2ef81a; board 3: Plain (nb-plain), fallback 8db8f9cda; board 1: +Spatial (nb-spatial),
  fallback b42c8c644. Edu requests still come first: a session yields between rows on request.

**Predictions** as the PREREG (each ratio within ±0.10 of its test-input ratio: imagick 1.131, nab 1.036, xz 1.029, perlbench
1.259 / 1.247; Full/+Spatial in [0.99, 1.05]); every output PASS. xz c1 alone is read as xz's second command, never as an
xz row (the PREREG's rule).

## Amendment 3 (runtime lane, 2026-12-16, before its boots): x264 on all three arms

**Twins.** CF and CS x264 train by the compiler lane (lpftrain/twin, 962M): rc 0 on all five commands, 23 output hashes,
specdiff 3/3 PASS, no OOM line, used peak 403,536 kB on both arms (x264 step; VmHWM 164,320 kB). PLM by this lane
(plaintrain/twin-grade): 5/5 commands rc 0, 23 hashes, specdiff 3/3 PASS, C=ok. The images are the PREREG's rows (CF fa29fd2d7d885bb8, CS
79d0473606fc6488, PLM 122a20a86c5ff256, re-hashed today), DTB16 as the PREREG, bound 108,000 + 1,800 s; 23.8 MB, so the
preflight's 20 MB working budget blocks alone, as on the Dec-7 campaign's x264 images (the orchestrator's existing rule).

**Sessions** (orch-train2.sh unchanged, group x264 alone), one per board, each waiting for that board's Amendment 2
session to end: board 2 Full (fallback 14f2ef81a), board 3 Plain (fallback 8db8f9cda), board 1 +Spatial (fallback
b42c8c644). Edu requests still come first.

**Predictions** as the PREREG: Full/Plain and +Spatial/Plain each within ±0.10 of the test-input ratio (0.999 / 0.999);
Full/+Spatial in [0.99, 1.05]; every output PASS.

mcf and xz c0 stay unregistered: the lead agreed (2026-12-16) to reduced inputs for those two, labelled "-red" and never
called SPEC train; they come by their own amendment after their twin checks.
