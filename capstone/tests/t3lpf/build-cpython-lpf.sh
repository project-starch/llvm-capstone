#!/bin/bash
# build-cpython-lpf.sh (nested lane, 2026-12-14): build-cpython.sh on the Optimized footing. The trap tree's build-virtual.sh
# cpython becomes the lp64d runtime tree's (c4/wt-lp64d, whose cpython port and build-virtual.sh equal wt-trap's), run through
# t3lpf/cpytree: symlinks to every top-level entry of that tree except capstone/ports, which is a copy with one edit,
# prepare-cpython-capstone.sh's two hard-coded '-target-abi lp64' (compiler-rt builtins, runtime) read
# CAPSTONE_VIRTUAL_FLOAT_ABI instead, as the tree's CMake and musl builds already do. With CAPSTONE_VIRTUAL_FLOAT_ABI=lp64d,
# llvm-parity, and the SDK's codegen given LPF's four target features (joined -Xclang= form) and the LPF arm's flags.
# The ports copy also carries a stamp in musl-capstone/prepare-musl-capstone.sh, so that build-musl-capstone.sh's second
# prepare of the same tree is a no-op (the tree's own fails at 0009 on a second run: attic/cpython-v2-reprepare).
# cpytree is its own local git repository (one empty commit, never pushed), because build.py records the tree's revision
# with git rev-parse (v3 failed there: attic/cpython-v3-nogit); the revision that matters is wt-lp64d's a37ed94c5a89.
# stock (0) and prot (1). Each image scanned.
main() {
set -u
source <hdd>/capstone/nested/t3lpf/env.sh
local T=$TL/cpytree n l OUT
export CAPSTONE_REPO_ROOT=$T CAPSTONE_TMP_ROOT=$TL/tmp JOBS=11 PYTHONDONTWRITEBYTECODE=1 CAPSTONE_VIRTUAL_FLOAT_ABI=lp64d
# musl from the archive the lp64d SDK was built from (v1 tried to fetch it and the host has no route: attic/).
export MUSL_ARCHIVE=<hdd>/capstone/dlpre-val/tmp-tip/musl-src/musl-1.2.5.tar.gz
export CAPSTONE_SDK_EXTRA_CODEGEN="-Xclang=-target-feature -Xclang=+relax -Xclang=-target-feature -Xclang=+c -Xclang=-target-feature -Xclang=+cap-base-rvc -Xclang=-target-feature -Xclang=+cap-auipcgp $FULLF_EQ"
export CAPSTONE_LLVM_BUILD_DIR=<hdd>/capstone/llvm-parity CAPSTONE_CLANG=<hdd>/capstone/llvm-parity/bin/clang
export CAPSTONE_LD_LLD=<hdd>/capstone/llvm-parity/bin/ld.lld
mkdir -p $TL/tmp
for arm in ${ARMS:-stock:0 prot:1}; do
  n=${arm%%:*}; l=${arm#*:}; OUT=$TL/cpython/$n
  [ -e $OUT ] && { echo "$OUT exists: stop"; return 1; }
  mkdir -p $TL/cpython
  echo "== $n $(date +%T)"
  CAPSTONE_VIRTUAL_LIFETIMES=$l $PIN bash $T/capstone/ports/common/application/build-virtual.sh cpython $OUT > $TL/cpython/$n.log 2>&1 \
    || { echo "$n build failed"; tail -20 $TL/cpython/$n.log; return 1; }
  tail -3 $TL/cpython/$n.log
  python3 $SCAN $OUT/image/cpython.dom > $TL/cpython/$n.scan 2>&1; echo "$n $(sha256sum < $OUT/image/cpython.dom | cut -c1-16) $(tail -1 $TL/cpython/$n.scan | cut -c1-200)"
done
echo "tree dirty: $(git -C <hdd>/capstone/c4/wt-lp64d status --porcelain | wc -l)"
}
main "$@"; exit
