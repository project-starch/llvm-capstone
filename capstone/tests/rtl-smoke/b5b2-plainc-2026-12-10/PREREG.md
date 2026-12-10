# plainc: Plain (nb-plain) timed under timer (c), the denominator of Full/Plain under (c) (runtime lane, 2026-12-10)

*Written and pushed before any boot.*

## Why

- **The goal.** The lead's goal is every stage at Full/Plain ≤ 1.30.
- **Timer (c) is ADOPTABLE** by sstchpm's rule (b5b2-sstchpm-2026-12-09).
- **An adversarial audit (2026-12-10) found:**
  - the cycle-window ratios are not the campaign metric (sstchpm RESULTS CORRECTION);
  - a Full/Plain under (c) needs Plain timed under (c) on production (non-HPM) images, never Full (c) divided by Plain
    (b);
  - Plain's full test has never run under (c).
- **The Full (c) numerators** come from vc4kab's A arms: nb-full on CF-SC-{mcf,gtr,ft}, three boards
  (PREREG 6aae4a2e9f49).

## Seal and images

- **Seal:** nb-plain 02aef4d75, the campaign's Plain seal, flashed on the board. Afterwards the board is flashed back
  to its fallback.
- **Each image equals its campaign Plain image except for the DTB.** The DTB is trapk/plain/caplifive-plain-sstc.dtb
  (riscv,isa with _sstc). Built by trapk/plain/make-payload-plain.sh with FW_FAST_RDTIME=y, like every campaign Plain
  image.
  - **PLM-SC-ft:** the campaign PLM-ft overlay (nested fulltest ovl1/plm). Its overlay.cpio and initramfs.cpio are
    equal to pay-plm-1/PLM-ft's.
  - **PLM-SC-mcf:** plaincamp's g1b overlay cut to mcf: lbm, nab and xz removed, stages.order and stages.bound cut.
    This is the same cut nol3ab made from CF-AGP-g1b to CF-AGP-mcf, and vc4kab's CF-SC-mcf is that image on the _sstc
    DTB.
  - **PLM-SC-gtr:** sstcnb's image.

| image | sha256 | bytes |
|---|---|---|
| PLM-SC-mcf | 41e35688199406e23584ac629cf4b337f0bf939bcce4f7479e8163f63ac6f6ae | 17467400 |
| PLM-SC-ft | d3b4a82e21c2e7812a2006347132e473821b3db58088cd04907ed71ff0a7fbe8 | 21661704 |
| PLM-SC-gtr | 4b422f4a418089e5f90a143a7920a9227211885c508be07249344008e6cd68dd | 21661704 |

## Run

- **`orch-plainc.sh`, on one board:**
  - flash nb-plain;
  - boots gtr ×3, mcf ×3 and ft ×1;
  - grader v2 Plain 15847123c9ca5236;
  - results-ft f56047dac0156a0c with ft-read-gate-plain e6aa83e85eb51141;
  - preflight 18a42a151b49;
  - the image rows above;
  - flash back to TAG0.
- **When:** board 3 after its kf2 session, before its vc4kab session.

## Reading

- **Plain (c):** the mean of the boots per stage.
- **Full/Plain (c):** vc4kab's nb-full CF-SC mean (A arms, N up to 3) divided by Plain (c). Both are timed seconds;
  the full test is read from results-ft's command windows.
- **Reported beside it:** Plain (c)/(b) against the campaign's Plain means (gcc 1,346.21 s, mcf 4,601.92 s, full test
  9,144.76 s).

## Predictions (written before any boot)

- **Plain (c)/(b):**
  - gcc in [0.985, 0.995] (the HPM boots' timed 0.9908);
  - mcf in [0.985, 0.995] (0.9910);
  - full test in [0.975, 0.995], since Plain's test.pl tick share is about twice its HPM stages'.
- **Full/Plain (c):**
  - gcc in [1.300, 1.310] (HPM timed 1.3051);
  - mcf in [1.328, 1.340] (1.3342);
  - full test in [1.275, 1.300].

## Dry run

dry-b3.orch.txt: a stubbed session on recorded Plain consoles. The consoles are sstchpm's PLM gtr, campaign npP3's g1b cut to mcf, and the PLM-ft console. All 7 boots READ, the Plain ft gate passed, and the fallback was flashed back.
