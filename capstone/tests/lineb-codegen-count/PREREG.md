# Line B's codegen half: B5TL1 against Plain-matched, instructions per SPEC test stage on the twin (pre-registration, 2026-12-01)

The runtime lane asked for this for the lead. Line B's Full/Plain time ratio is 1.146 over seven test stages, against
P1's 1.087 (measurements doc, "Line B against Plain, first readings"). Runtime's attribution kit puts almost all of it
between Plain-matched natives and B5TL1 natives on the same core, kernel and firmware. This run splits that step into
instructions and CPI:
- **instructions:** the codegen and the runtime's user-mode code;
- **CPI:** the microarchitecture.

The same boot counts B5TL1's x264 with the WORD_SIZE patch (tests/x264-word-size), so the direction of x264's
instruction change is known before any board boot of it.

## Method

spec8-twin-count's method exactly (tests/spec8-twin-count, PREREG f9745ba5ae33), one boot:
- the trap twin: qemu-crv, fw-y, the pinned kernel 749fed2606e3ebca, -m 963M, sublet.dom_binfmt=1;
- capmix3.so (28cd91878951c61c) at shift 4;
- every benchmark command bracketed by mark1/mark2;
- x264's ldecod line replaced by a cp of the host-decoded input;
- each stage killed 10,800 s after it starts.

The rootfs is the board's base-rootfs.cpio (dd2dd8ff), the campaign images'.

Stages, in boot order:

| stage | native image (sha256, first 16) | |
|---|---|---|
| 538.imagick_r-b5 | B5TL1 a666e331f10d73cc | reader control |
| 502.gcc_r-b5 | B5TL1 f800e015d161c911 | B5TL1's own gcc (spec8's LSHOFF gcc differs in two objects) |
| PLM-519.lbm_r … PLM-525.x264_r | Plain-matched, tests/line-b-plain MANIFEST.json: lbm e20167555db0c00e, mcf d1dafbfa6715e115, nab 1d8f590910692234, xz d6df063ae6ba293a, gcc d11c11ae6c4a2727, imagick b461c489b84ebfbc, perlbench b91c1c2fbfe816b1, x264 fe7092b29993f6e5 | |
| 525.x264_r-w | B5TL1 x264 with osdep-word-size.patch, 0dcbce43a7be0d65 | |

The reader is lbcount.py. Per native command it reads mark2's table minus mark1's.
- **Image instructions:** summed over the image range.
  - A .dom image's range runs from its sublet "enters" base over the ELF's loaded span, as in count8.py.
  - A Plain-matched image is a static EXEC linked at 0x10000, so its range is its LOAD span.
- **Kernel instructions** (buckets at or above 2^38) and the **rest** are reported beside the image count.
- On spec8's LSHOFF capture, the reader reproduces count8.py's eight stage counts exactly. That is the .dom path's
  control.

The B5TL1 side of each ratio is spec8 LSHOFF's count from that boot:
- B5TL1's own image for seven programs;
- gcc from this boot's 502.gcc_r-b5.

## Predictions

1. **The reader control:** 538.imagick_r-b5 reads 94,485,673 ± 3,000, the LSHOFF count of the same image (spec8 read a
   cross-boot offset of 2,120).
2. **The Plain path reads.** Every PLM command's image count is non-zero, and its image count is at least 90 % of
   image + rest.
3. **Outputs:**
   - Each PLM stage's hash set equals B5TL1's for the data files.
   - x264's stream is eddbb3318627f3b0… in PLM-525.x264_r and in 525.x264_r-w (FULL-STREAM.md). In spec8's LSHOFF it
     was 0e453c44….
4. **The hypothesis to test.** Early-November counts on an older Plain build put B5TL1's instruction counts close to
   Plain's:
   - lbm, mcf, xz and imagick within about 3 %;
   - nab about +15 %;
   - gcc about +20 %.
   - Predicted: **the geometric mean of B5TL1 / PLM image instructions over the seven non-gcc stages lies in
     [0.95, 1.08]**, well under the time ratio 1.146.
5. **x264 with the patch** against B5TL1's x264 (506,620,171,651): the direction is not predicted, and |Δ| < 2 %.

## Decision rule (written before the boot)

- If the seven-stage instruction geomean is ≥ 1.10, codegen and runtime explain most of the 1.146. The flags and
  codegen differences are then named per stage.
- If it is ≤ 1.05, most of the 1.146 is CPI. It goes to the rtl lane with the per-stage instruction ratios beside the
  time ratios.
- Between the two, the split is reported per stage.

**What this cannot show:**
- cycles, or why CPI differs;
- kernel time on the board. Plain here runs on the trap-route kernel, not the Plain kernel, so its kernel
  instructions are not the Plain arm's.
