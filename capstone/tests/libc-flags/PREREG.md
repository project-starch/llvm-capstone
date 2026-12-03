# libc's build flags: -capstone-direct-calls and -fjump-tables for libc, on the twin (pre-registration, 2026-12-03)

Written by the compiler lane before the boot. The lead's lever list (relayed by the runtime lane, 2026-12-03) asks for
libc to be built with the application's call and switch codegen. It names three flags. libc already has
`-fomit-frame-pointer`: sdk-build-traplean1.sh sets MUSL_CAPSTONE_EXTRA_CFLAGS to it. So two flags are open:
`-mllvm -capstone-direct-calls` and `-fjump-tables`.

**The question:** how many user instructions does adding the two flags to libc remove from each SPEC stage? This is a
twin count, not a time.

## The SDKs and images

- **The measured SDK's source is afeace3b2e0d** (ISSUES C-88, corrected at dev 30e3d5814a53). The same script
  (c4/libcflags/sdk-build2.sh, sdk-build-traplean1.sh with the tree and SDK_OUT as parameters), at that tree,
  reproduces all three measured archives byte for byte:

  | archive | sha256 |
  |---|---|
  | libc | 2a42a0cb7351e36e |
  | runtime | e1a30f9bd74f6120 |
  | builtins | 70a54a204073e021 |

- **The variant SDK, sdk-L1b:** the same script with MUSL_CAPSTONE_EXTRA_CFLAGS = `-fomit-frame-pointer -mllvm
  -capstone-direct-calls -fjump-tables`. Its libc is b65c6db09ac053c5. Its runtime and builtins are byte-equal to the
  measured ones.
- **Two arms by build-arm.sh,** with B5TL1's compiler and flags:
  - **B5TL1LR** (the reproduced SDK) is byte-identical to B5TL1 in all 11 executables: the reproduction control;
  - **B5TL1LC** (the variant SDK) differs in all 11, because libc is linked into every image.

## The boot

One trap-twin boot, under the QEMU lock, by lbcount's method:
- qemu-crv, kernel trapk-749fed26, fw-y, -m 963M;
- capmix3 at shift 4;
- every command bracketed by mark1/mark2.

The initramfs (063c673bd9697030) holds the same seven stages for each arm, B5TL1 first, then B5TL1LC. Only bin/native
differs between the arms:
- gcc train01, the gcc train kit's CF stage;
- perlbench makerand;
- mcf, nab, lbm, xz (12 commands) and imagick, B5TL1's board stages.

Scripts in c4/libcflags/count:

| file | sha256 (first 16) |
|---|---|
| make.sh | e09a96c919fd8785 |
| drive.py | 5b9818098d683b5f |
| libcount.py | 8eb789799594a444 |

libcount.py is lbcount2.py with each stage's ELF taken from its arm prefix, run at LBC_SHIFT=4.

## Reading

- Per stage and arm: image instructions, and image + other user, as lbcount reads them.
- The delta is B5TL1LC − B5TL1, absolute and in %.
- Outputs: each arm's stage hash set, which must be equal between the arms.

## Predictions

1. **Reader control:** B5TL1-538.imagick_r reads 94,485,868 ± 3,000 image instructions (lbcount's reading of this
   image).
2. **Outputs equal** between the arms on every stage.
3. **No stage gets more instructions.** Removed: perlbench 0.1-2 %, gcc 0.1-1 %, every other stage at most 0.5 %.
   Perl and gcc spend the most in libc (malloc, free, memmove, memset; history 20-11-2026_21-45-00).

## Rule

- **Adopt** (propose for the measured SDK definition and the SDK default) if the variant removes at least 0.2 % of
  image instructions on any of perlbench, gcc, xz or mcf, and adds none anywhere, with outputs equal. The time effect
  is then for the board, beside the placement band.
- **Otherwise,** report it and do not adopt.

## What this does not show

- Time.
- The runtime's and builtins' flags, which are unchanged here.
- x264, which is not in this boot.
