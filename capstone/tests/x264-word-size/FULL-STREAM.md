# The full 156-frame stream with the fix applied: equal to Plain's and decoded exactly (2026-11-30)

**Result.**
- With osdep-word-size.patch, B5TL1's x264 writes the full test stream byte-identical to Plain's.
  - Both are eddbb3318627f3b0…, 2,116,664 B.
- That stream decodes completely: 156 frames.
- Every decoded frame equals the encoder's own deblocked reconstruction, byte for byte.
- The unpatched Capstone stream (BuckBunny_New.264, 0e453c44…) is still not decoded here.

## 1. The encodes, on the twin

One boot ran the encodes and the decodes, under the global QEMU lock:
- the init: ktest's fullinit2.c, 93ecb417a5054347;
- the kernel: trapk-749fed26;
- the firmware: sbi-keep-run fw-y.

| encoder | image (sha256, bytes) | args | stream |
|---|---|---|---|
| B5TL1 x264, patched (x264fix) | x264_r.strip.dom 0dcbce43a7be0d65, 642,240 | `--dumpyuv 50 --frames 156 -o fix.264 BuckBunny.yuv 1280x720` | eddbb3318627f3b0…, 2,116,664 B |
| Plain-matched x264 | x264_r_base.plain-matched fe7092b29993f6e5, 705,736 | the same, `-o plain.264` | eddbb3318627f3b0…, 2,116,664 B |

- **The input:** BuckBunny.yuv, c3a3d3e272a82bb6…, 215,654,400 B.
- **The patched image:** the arm's own x264 build, with osdep.h patched, 36 objects recompiled and relinked. Nothing else differs.
  - The unpatched image strips to f686fe9679b04d69, the arm's image.

**The twin's decodes are VOID: a full filesystem, not the stream.**
- Both runs of B5TL1's ldecod (b624ecdd5437252b) stopped on `write_out_picture: error writing to YUV file`, status 244.
  - The fix.264 run printed 135 frame lines, the last `00135( P )`; the plain.264 run printed 133, the last `00133( P )`.
  - The write error is the only error, warning or failure line in either run.
- The guest's rootfs is RAM: 802,624 KiB available. It held:
  - the 215,654,400 B input;
  - the encoders' dumps;
  - one 215,654,400 B output per decode.
- The two outputs differ in size (182,947,840 and 180,830,208 B) because the free space at each decode differed.
- Neither output is a reading.

## 2. The decode, on the host

The decode question is now about the bytes eddbb331…, so it was answered natively.
- **The sources:** SPEC's own 525.x264_r tree (tree-plain-matched).
- **The build:** SPEC's simple-build-{ldecod,x264}_r-525.sh with `-g` replaced by `-O2`, gcc 13.3.0, x86-64.
  - ldecod_r: d8eb106119fe5fb2.
  - x264_r: b5cfe7b64855d240.

**Each step reproduces the twin first:**
1. **Native ldecod** decodes SPEC's test BuckBunny.264 (d9289c034f458070) to **c3a3d3e272a82bb6…, 215,654,400 B**: the twin's input exactly.
2. **Native x264, with the twin's args,** writes **eddbb3318627f3b0…, 2,116,664 B**: the twin's two streams exactly.
3. **Native ldecod on that stream:** rc 0, no error line, **215,654,400 B = 156 × 1280×720 4:2:0 frames** (4d22a3c20074d3a5).

**Against the encoder's reconstruction:**
- **SPEC's dumps** (`--dumpyuv 50`: frames 0, 50, 100, 150, 155):
  - Frames 0 (IDR), 100 (B, referenced) and 155 (P) are equal to the decoded frame.
  - **Frames 50 and 150 differ:** 2.63 % and 3.17 % of bytes, at most 5 and 6 levels, PSNR 62.0 and 61.1 dB.
  - Both are non-reference b-frames (dec.log `00050( b )`, `00150( b )`).
  - The cause is in the encoder: encoder.c:1579 `b_deblock &= b_hpel || h->param.psz_dump_yuv;`. A frame nothing references (`b_kept_as_ref` false) is not deblocked unless upstream's `--dump-yuv` is set. SPEC's `--dumpyuv` sets only `tga_dump_rate` (x264.c:996–998).
  - So SPEC dumps non-reference frames before deblocking, while the decoder deblocks them as the standard requires.
- **The decisive test:** the encode re-run with upstream's `--dump-yuv full-recon.yuv`, so every frame is deblocked and the whole sequence is dumped.
  - The stream is **unchanged, eddbb3318627f3b0…**: deblocking an unreferenced frame does not touch the bitstream.
  - **All 156 decoded frames equal the reconstruction byte for byte.** Both files are 4d22a3c20074d3a5, 215,654,400 B.
- **The compare can fail.**
  - Decoded frames 50 and 150 against SPEC's pre-deblock dumps: unequal.
  - Decoded frame n against the dump of a different frame: (0, 50), (50, 100), (155, 150) and (154, 155), all unequal.

## What this shows and does not show

- **Shown:**
  - The fix makes B5TL1's x264 write Plain's full stream.
  - That stream is valid H.264, decoded completely and exactly by the JM reference decoder.
- **Its premise is the hash:** the stream decoded on the host is the twin's stream by sha256, not by assumption.
- **Not shown:**
  - whether B5TL1's own ldecod decodes it to the end. It printed 133 and 135 frame lines without an error before the filesystem filled.
  - whether the unpatched stream 0e453c44… fails beyond the first header the README reads;
  - the fix's time effect on silicon;
  - any SPEC key or campaign change. Those are the lead's decision (README, Decisions).
