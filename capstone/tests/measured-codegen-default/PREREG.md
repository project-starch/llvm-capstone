# The measured codegen default: CAPSTONE_APPLICATION_MEASURED_CODEGEN ON (pre-registration, 2026-12-03)

Written by the compiler lane before either check runs. **The decision is the lead's** ("YES to landing what the final
arms actually ran", relayed by the runtime lane, 2026-12-03). With the measured codegen default ON, a dev SDK build
compiles applications with the Line B Full arm's flags (B5TL1's, at C-89's adjust 0) unless told otherwise.

**The change** (branch compiler/measured-codegen-default): ApplicationCodegen.cmake's option default goes OFF → ON, and
its comment is updated. Nothing else changes.

It lands only if both checks below meet their bars.

## Check 1: does dev's compiler, under the flipped default, build B5TL1's images?

This is the codegen half only. dev does not carry the measured runtime (ISSUES C-88), so the runtime half is pinned to
B5TL1's own SDK, as the runtime lane proposed.
- **The compiler:** clang and lld built from dev f048bd1362e6 (llvm/clang/lld equal to compiler/c89-shrinkto-adjust0's
  tree), in llvm-devf048. Same configuration as llvm-c9 (Release, assertions, clang+lld, X86/RISCV/Capstone, ccache).
- **The arm** (perf/cclever/arms/B5TL1DV, built by build-arm.sh):
  - B5TL1's pinned SDK (sdk-traplean1: runtime, libc, builtins, link script, the capstone-cc wrapper);
  - sdk.json's codegen = `-DCAPSTONE_RUNTIME_TRAP=1` (the trap runtime's define, part of the runtime half), then
    dev's VirtualCodegen list, then dev's ApplicationCodegen list with MEASURED and REDUNDANT_BOUNDS both ON;
  - cc and ld from llvm-devf048;
  - no base or extra flags (`ARM_BASE_FLAGS=""`, extra-flags empty), so every codegen word comes from the default.
- **Its flag set equals B5TL1A0's effective set exactly** (B5TL1A0: B5TL1 rebuilt at adjust 0, C-89), compared as sets of
  `-mllvm` options, target features, ABI and other words.
- **The comparison,** each of the 11 executables against B5TL1A0:
  - cmp first;
  - where they differ, the section table, then per-section bytes, then per-function disassembly.
- **Prediction: not byte-identical on every image.** dev carries default-on compiler fixes that landed after the
  measured compiler 29027126f39b and after history 20-11-2026_18-28-19's comparison (which found dev's compiler
  reproducing all 11 measured images, the only difference being the compiler's version string). They include:
  - C-46: MOVC is side-effecting;
  - C-74: globals behind a sub-word atomic are padded and aligned;
  - C-56: undefined weak symbols;
  - C-57, C-68 and C-63.
  Any of these can change SPEC code.
- **The bar:** every differing function or data object is attributed to a named dev commit by reading the diff, or the
  check reports it UNATTRIBUTED.
  - An unattributed difference blocks the landing.
  - An attributed one does not: the default then builds "B5TL1's code with dev's later fixes", and the landing message
    says so.

## Check 2: the nine virtual gates, control against treatment (C5's method)

C5's A/B (tests/c5-driver-defaults) is repeated on kit-c5 with c4/c5/arm.sh's recipe: run-arm.sh `--mode off`, all nine
gates, the shared QEMU lock, CROSS_GCC and MUSL_ARCHIVE as C5, and the compiler llvm-devf048 on both arms.
- **control:** dev f048bd1362e6 unchanged (c4/wt-mcd-ctl);
- **treatment:** the same plus the flip (c4/wt-mcd-trt).

Each arm builds its own SDK, contract images and applications. Its images.sha256 is recorded, and the images that
differ are listed before the gates run.

**The bars:**
1. **The control first, alone:** rc=0 on hosted, runtime, nodes, malloc, pin-ahead, fp, pthread and step-hooks; every
   SLOTS line ['32']; no MODE_CHECK_FAILED; memcached's FAIL set exactly {fx18_prediction, fx18_trigger, fx24_trigger},
   C5's bar. Anything else stops the run before the treatment, and the kit's state is reported.
2. **The treatment, then `compare.py arm-ctl arm-trt`:** IDENTICAL, i.e. exit 0, every gate's FAIL set equal, and no row
   NOT RUN. A DIFFERENT gate blocks the landing until it is explained. INCOMPLETE is not a pass.

**Prediction:** IDENTICAL. The flip adds +relax, +c, +cap-base-rvc, shrinkto-globals (adjust 0), direct-calls,
fold-global-lo, disable-cost-per-use and memcpy-align-dispatch to every application. The measured arm ran all of these
on the SPEC corpus without a functional difference, and the gates' own programs have not run them before.

## What this does not show

- That dev's runtime builds B5TL1's images (C-88, the runtime lane's landing).
- Any time: neither check is a measurement.
