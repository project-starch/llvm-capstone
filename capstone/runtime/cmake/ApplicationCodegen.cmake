# Code generation for application compiles only: capstone-cc reads it from sdk.json's codegen, after the profile's
# (VirtualCodegen.cmake). The SDK's runtime, builtins and libc are built without it, as the measured SDKs were.
#
# CAPSTONE_APPLICATION_REDUNDANT_BOUNDS (default ON, programme item C5): drop a global's SHRINKTO / SHRINK
# narrowing where every access through it is in bounds at a constant offset, also for a global the unit only
# declares. The declared-size case records its assumption in .capstone.size_assume, and capstone-cc's link checks
# every record against the image's definitions (compiler.py check_size_assumptions). An object linked by ld.lld
# directly skips that check, so a declared size that disagrees with the definition would go unnoticed there.
#
# CAPSTONE_APPLICATION_MEASURED_CODEGEN (default ON since 2026-12-03, the lead's decision): the rest of the Line B Full
# arm's (B5TL1, and P1's FRCDKMSa3) application flags. With it, a compile with no codegen flags of its own is the
# measured arm's compile; OFF gives the plain virtual profile plus the redundant-bounds pair.
#   SHRINKTO's end adjustment is 0 here (ISSUES C-89): every Line B seal, and P1 from d83d3a633, carries R-32's fix
#   (capstone-ariane 0ab365c26), under which SHRINKTO gives exactly imm bytes; the measured images were built with 1,
#   which grants each narrowed global one byte more. The two builds differ only in SHRINKTO immediates, each one lower
#   (all 11 B5TL1 executables, c4/c89/stodiff.py), so no instruction, address or data byte moves.
option(CAPSTONE_APPLICATION_REDUNDANT_BOUNDS "Applications drop provably redundant global narrowing (C5)" ON)
option(CAPSTONE_APPLICATION_MEASURED_CODEGEN "Applications compile with the Full arm's flags" ON)
set(CAPSTONE_APPLICATION_CODEGEN)
if(CAPSTONE_APPLICATION_MEASURED_CODEGEN)
  list(APPEND CAPSTONE_APPLICATION_CODEGEN
    -Xclang -target-feature -Xclang +relax -Xclang -target-feature -Xclang +c
    -Xclang -target-feature -Xclang +cap-base-rvc
    -mllvm -capstone-shrinkto-globals -mllvm -capstone-shrinkto-end-adjust=0 -mllvm -capstone-direct-calls
    -fomit-frame-pointer -fjump-tables
    -mllvm -capstone-fold-global-lo -mllvm -capstone-disable-cost-per-use -mllvm -capstone-memcpy-align-dispatch)
endif()
if(CAPSTONE_APPLICATION_REDUNDANT_BOUNDS)
  list(APPEND CAPSTONE_APPLICATION_CODEGEN
    -mllvm -capstone-drop-redundant-shrink -mllvm -capstone-drop-redundant-shrink-declarations)
endif()
