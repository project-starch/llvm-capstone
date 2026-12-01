#!/bin/bash
# build-cpy-corpus.sh (nested lane, 2026-12-01): CPython's allocator-boundary-repros image for B5b-2's trap route, the
# virtual-malloc arm (configuration virtual-cpython), by the runner README's own recipe
# (runners/virtual/README.md: `CPY_TEST_CAPI=1 build-virtual.sh cpython OUT`, a corpus SDK: CAPSTONE_SDK_CORPUS=1) from
# b5b2/wt-trap (CAPSTONE_REPO_ROOT) with llvm-c9, JOBS=6. Not the Table 3 images (b5b2/cpython/{stock,prot}): those
# have no CPY_TEST_CAPI and their SDK carries the Full arm's codegen, not -fno-builtin. Image scanned and checked for
# trap_altstack. Refuses an existing output.
main() {
set -u
for v in $(env | sed -n 's/^\(CAPSTONE_[A-Z0-9_]*\)=.*/\1/p'); do unset "$v"; done
local B5=<hdd>/capstone/nested/b5b2 T=<hdd>/capstone/nested/b5b2/wt-trap OUT=<hdd>/capstone/nested/b5b2/corpus/cpy/malloc
local L=<hdd>/capstone/llvm-c9/bin
[ -e $OUT ] && { echo "$OUT exists: stop"; return 1; }
mkdir -p $(dirname $OUT)
export CAPSTONE_REPO_ROOT=$T CAPSTONE_TMP_ROOT=$B5/tmp JOBS=6 CAPSTONE_SDK_CORPUS=1 CPY_TEST_CAPI=1
# v2: build.py's relink SDK (image/sdk) records only CAPSTONE_SDK_EXTRA_CODEGEN, not CAPSTONE_SDK_CORPUS, so without this
# the runners' C-81 gate (tools/check-sdk-builtins.py) refuses the build: v1's image/sdk read "neither flag" while
# source/runtime (the compile SDK) read -fno-builtin.
export CAPSTONE_SDK_EXTRA_CODEGEN=-fno-builtin
export CAPSTONE_LLVM_BUILD_DIR=<hdd>/capstone/llvm-c9 CAPSTONE_CLANG=$L/clang CAPSTONE_LD_LLD=$L/ld.lld CAPSTONE_LLVM_BIN=$L
echo "== malloc $(date +%T)"
CAPSTONE_VIRTUAL_LIFETIMES=0 taskset -c 16-27 nice -n 10 bash $T/capstone/ports/common/application/build-virtual.sh cpython $OUT \
  > $OUT.log 2>&1 || { echo "build failed"; tail -20 $OUT.log; return 1; }
tail -3 $OUT.log
local d=$OUT/image/cpython.dom rc=0
python3 $B5/scan_illegal.py $d > $d.scan 2>&1 || rc=$?
echo "scan rc=$rc $(head -c 200 $d.scan)"
$L/llvm-nm $d 2>/dev/null | command grep -ac ' trap_altstack$' | sed 's/^/trap_altstack symbols: /'
python3 $T/capstone/bug-corpora/tools/check-sdk-builtins.py $OUT 2>&1 | head -4
$L/llvm-nm $d 2>/dev/null | command grep -ac ' check_pyobject_freed_is_freed$' | sed 's/^/_testcapi check_pyobject_freed_is_freed: /'
echo CPY-CORPUS-BUILD-DONE $(date +%T)
}
main "$@"; exit
