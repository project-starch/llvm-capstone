# Code generation for virtual C: every application, its runtime and builtins.
# capstone-cc reads the same list from sdk.json, and musl's build
# (ports/musl-capstone/survey-musl-capstone.py --profile virtual) passes the same flags.
# Virtual C runs the F and D extensions in hardware; QEMU's supervisor keeps
# each context's f registers and fcsr. The calling convention is
# CAPSTONE_VIRTUAL_FLOAT_ABI (cache or environment): lp64 (the default), where
# floating-point arguments and results travel in integer registers and no f
# register is callee-saved, or lp64d, where they travel in fa0-fa7 and fs0-fs11
# are callee-saved, as on riscv64 Linux. This target does not accept -mabi=,
# hence -target-abi. musl's build reads the same variable.
# +movc-keeps-integer-source: capstone-qemu's MOVC keeps an untagged source
# (Q-04, decided 2026-10-14), so the C-32 STC+LDC rewrite of live-source copies
# is off. The physical profile keeps it until the bitstream has Q-04 (b).
# CAPSTONE_VIRTUAL_MOVC_KEEP (cache or environment, default ON) = OFF/0 writes
# -movc-keeps-integer-source instead: the rewrite is back on, for images bound for
# a bitstream WITHOUT Q-04 (b), whose MOVC nulls an untagged source (ISSUES C-32;
# the lead's remedy (b), 2026-10-20). musl's build reads the same variable.
if(NOT DEFINED CAPSTONE_VIRTUAL_MOVC_KEEP)
  if(DEFINED ENV{CAPSTONE_VIRTUAL_MOVC_KEEP})
    set(CAPSTONE_VIRTUAL_MOVC_KEEP "$ENV{CAPSTONE_VIRTUAL_MOVC_KEEP}")
  else()
    set(CAPSTONE_VIRTUAL_MOVC_KEEP ON)
  endif()
endif()
if(NOT DEFINED CAPSTONE_VIRTUAL_FLOAT_ABI)
  if(DEFINED ENV{CAPSTONE_VIRTUAL_FLOAT_ABI})
    set(CAPSTONE_VIRTUAL_FLOAT_ABI "$ENV{CAPSTONE_VIRTUAL_FLOAT_ABI}")
  else()
    set(CAPSTONE_VIRTUAL_FLOAT_ABI lp64)
  endif()
endif()
if(NOT CAPSTONE_VIRTUAL_FLOAT_ABI MATCHES "^(lp64|lp64d)$")
  message(FATAL_ERROR "CAPSTONE_VIRTUAL_FLOAT_ABI is lp64 or lp64d, not '${CAPSTONE_VIRTUAL_FLOAT_ABI}'")
endif()
if(CAPSTONE_VIRTUAL_MOVC_KEEP)
  set(CAPSTONE_VIRTUAL_MOVC_FEATURE +movc-keeps-integer-source)
else()
  set(CAPSTONE_VIRTUAL_MOVC_FEATURE -movc-keeps-integer-source)
endif()
set(CAPSTONE_VIRTUAL_CODEGEN
  -DCAPSTONE_RUNTIME_TRAP=1
  -mllvm -capstone-gp-free -mllvm -capstone-image-gp
  -Xclang -target-feature -Xclang +f -Xclang -target-feature -Xclang +d
  -Xclang -target-abi -Xclang ${CAPSTONE_VIRTUAL_FLOAT_ABI}
  -Xclang -target-feature -Xclang ${CAPSTONE_VIRTUAL_MOVC_FEATURE})
# Under lp64d an assembled object must carry the double-float ABI flag too, or
# lld refuses to link it with the C objects ("different floating-point ABI").
# The driver passes no ABI to the Capstone assembler, so the two steps it runs
# are spelled out: preprocess with the virtual codegen (which also defines
# __capstone_float_abi_double, read by setjmp.S), then cc1as with F, D and the
# ABI. Against the driver's objects this changes e_flags and nothing else
# (start.S, setjmp.S and set_thread_area.S compared byte for byte, 2026-12-09).
# Directory scope only: set where this file is included at a directory's top,
# after project(), since the second step names the compiler by its path (the
# <CMAKE_ASM_COMPILER> placeholder carries the driver's -target, which cc1as refuses).
if(CAPSTONE_VIRTUAL_FLOAT_ABI STREQUAL "lp64d")
  set(CMAKE_ASM_COMPILE_OBJECT
    "<CMAKE_ASM_COMPILER> <DEFINES> <INCLUDES> <FLAGS> -Xclang -target-feature -Xclang +f -Xclang -target-feature -Xclang +d -Xclang -target-abi -Xclang lp64d -E -x assembler-with-cpp -o <OBJECT>.s <SOURCE>"
    "\"${CMAKE_ASM_COMPILER}\" -cc1as -triple capstone64-unknown-unknown-elf -filetype obj -mrelocation-model static -target-feature +f -target-feature +d -target-abi lp64d -o <OBJECT> <OBJECT>.s")
endif()
