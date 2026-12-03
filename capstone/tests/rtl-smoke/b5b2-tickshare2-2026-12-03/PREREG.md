# b5b2-tickshare2-2026-12-03: Line B's timer-tick shares on gcc train, imagick, perl full test and x264 (PREREG)

Runtime lane, 2026-12-03. Written before any boot of these images and before their twin read.

## Why

The lead asked why Line B's Full/Plain (1.193 over the paper's eight stages) exceeds the paper's (1.087 as measured,
1.1815 with ticks removed). b5b2-tickshare measured Line B's tick shares on lbm, nab, xz, mcf and perlbench makerand.
With them, tick-free Line B and tick-free P1 (the paper's own shares, Full 0.455 %) agree within ±2 % on both arms on
lbm, nab and mcf. Plain agrees within 1.4 % on all four. On xz Line B's Full is 9 % faster. So ticks explain those four.

On the other four stages, Line B Full is slower than P1 Full in time as measured: gcc train +8.8 %, x264 +6.9 %,
perlbench full test +4.7 %, imagick −1.7 %. Line B's shares there are unmeasured.

The compiler lane's per-benchmark twin counts show that Line B Full executes no more user instructions than P1 Full:
- x264 encode −0.30 %;
- gcc test −0.48 %;
- perlbench makerand −0.005 %;
- imagick −0.94 %.

gcc train01 and perl test.pl counts are being taken. So the excess is per instruction: ticks, kernel, firmware or core.
This kit measures the ticks' part.

## Method (b5b2-tickshare's)

The campaign's own overlays run on the HZ=250 kernels (trapk/fpga-hz250, trapk/plain-hz250), with FW_FAST_RDTIME=y,
built by build-ts2.sh. r = T(250 Hz)/T(100 Hz), and s = (r − 1)/(2.5 r − 1), the paper's formula.

perlbench's full test is the exception (nested lane's kit).
- Its CF board runs used the pselect sigset-loader kernel (fpga-final plus runtime 1d4ecda3f49f's patch). So CF250-ft's
  kernel is a cp -a copy of fpga-hz250 with that patch applied -p1.
- The four base files equal fpga-final's. The patched files are byte-equal to nested's kcf, and .config equals
  fpga-hz250's apart from INITRAMFS_SOURCE.
- It is built by nested's make-payload-ft.sh pointed at that copy. The overlays are nested's
  fulltest/ovl1/{cf,plm}. PLM250-ft is built with plain-hz250's make-payload-plain.sh.

| image | sha256 | bytes | HZ=100 partner (T100) |
|---|---|---|---|
| CF250-gtr | 46deb79807eaba948dcb30fe2492b6cd2e0436a9e7b8b6e6c586a590b950a131 | 21,663,240 | b5b2-gcctrain CF, 1,926.82 s |
| PLM250-gtr | 1597f1a7dd1c32f1b21d3cbf88a814a580965ed09dd46a8db10c6d2d1f3c6bea | 21,662,728 | b5b2-gcctrain PLM, 1,382.87 s |
| CF250-g2i | 52552e721a6fb36f08191fd5bc7d3dc135d2711e995171333e7b4672a547a4e9 | 17,468,936 | campaign CF imagick, 11.21 s |
| PLM250-g2i | bf29cedf42191cb27b752da94349786b4c8e0abde35ff33b4ad92126d2448e4a | 17,468,424 | Plain campaign imagick, 9.725 s |
| CF250-ft | 1cbda751ba61a80f5ba0641b8a6fe4206b88f6a565f0833d9b41d52830d92201 | 21,663,240 | nested's CF full-test three-run mean |
| PLM250-ft | cd2e62c54809254110ab7ddbc57b3813e72f12bd10cf1c284ac65c264cd4ee88 | 21,662,728 | nested's PLM full-test mean, 9,987.33 s |
| CF250-x264b | 600168f46322627f658d2efd2e9ff555b83d265c56eaac880be201cf448f11e6 | 21,663,240 | campaign CF x264b, 32,819.30 s |
| PLM250-x264b | c52897561cc881fa733e2d37f4c13fee15529b1b85f4a32bb4d435001323b4b2 | 21,662,728 | Plain campaign x264, 31,375.59 s |

x264 here is the campaign's x264b, not the x264w build. Its share stands in for x264w's: the two builds differ by 0.2 %
in time on CS.

## Twin (before any boot)

The kernels' HZ=250 configurations passed their twin in b5b2-tickshare (Amendment 1, 6697c25ed10c), and every overlay
passed its own HZ=100 twin. Two new combinations are twinned here, each graded by grade-spec-chain-v2:
- CF250-ft, the new patched kernel, by nested's twin-ft recipe. Required: perlbench test.out d9e88cdc (leaky-magic.t
  only, as nested's CF), and makerand.out equal to SPEC's.
- CF250-gtr, by camp-twin.sh's recipe. Required: gcc train PASS.

The twin read goes into Amendment 1, before any boot.

## The sessions (proposed, after the campaign's last rows; fillers yield)

- **CF, a b42c8c644 board:** CF250-gtr, CF250-g2i ×3, CF250-ft, then CF250-x264b last.
- **PLM, a board flashed to rvbase 8db8f9cda:** PLM250-gtr, PLM250-g2i ×3, PLM250-ft, then PLM250-x264b last, then
  the flash back.
- Read gate, grading and bounds are each stage's own kit's. imagick runs three times because one run is ~11 s.

## Predictions (before any reading)

- **U1.** r > 1 on every stage and arm.
- **U2.** s_PLM lies in [3 %, 11 %] and s_CF in [3 %, 12 %] on every stage. b5b2-tickshare read 3.2-4.2 % and
  4.3-5.7 %.
- **U3, the decision rule, no band.** With ticks removed from both lines per stage, compare Line B Full/Plain to P1's
  tick-free ratio (spec-runtime.dat fullpct: gcc 1.3146, imagick 1.1644, perlbench 1.3533, x264 1.0089).
  - If the two lie within ±2 % on a stage, ticks explain that stage.
  - Otherwise its residual is reported by size and sign, and it goes to the per-instruction investigation (kernel
    instructions per command, then the HPM probes).

## Does not establish

- Where the per-instruction residual goes.
- Anything about the +Spatial arm. It is not run here, and CS shares are assumed to be CF's.

## Amendment 1 (runtime lane, 2026-12-03): the twin read; before any boot

**CF250-ft** ran by nested's twin-ft recipe (twin-ft250.sh: the payload's own Image, fw-y, 962M, qemu-crv). It matches
nested's CF twin (fulltest/twin-ft1cf) exactly:
- test.out sha16 d9e88cdc9c12ac02 (leaky-magic.t only, as nested's CF), and makerand.out 539d02dc10fabf70;
- grade v2 reads the same MISS as nested's CF twin, and their grade texts are identical apart from times and addresses.

So the patched HZ=250 kernel does the same work as nested's loader kernel kcf, which was the matching condition.

**CF250-gtr** ran by camp-twin's recipe and graded PASS: `B5B2-SPECCHAIN C=ok B5TL1-502.gcc_r=PASS done=yes`.

The other images use kernels and overlays already twinned in b5b2-tickshare (Amendment 1) and in their own kits.
- **Read gate.** Each stage's own kit's, with the board lane's bounds. CF ft's grade is the full test's MISS by
  design; it reads as nested's kit reads it (results-ft.py).
- **Size proofs.** Boot 01 (gtr) on each arm is that arm's size proof: 1,024 B above the largest plain bake on its seal.
- **Tier 1.** CF250-ft (boot 05) is the new patched kernel's Tier 1.
