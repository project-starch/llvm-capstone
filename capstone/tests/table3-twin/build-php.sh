#!/bin/bash
# build-php.sh (nested lane, 2026-11-30; build-cpython.sh with the application changed): PHP for B5b-2's trap route, for
# Table 3's PHP row ("a tenth of bench.php, one binary with the patch off/on"): the trap tree's own build-virtual.sh php
# (b5b2/wt-trap, CAPSTONE_REPO_ROOT) with CAPSTONE_VIRTUAL_LIFETIMES=1, i.e. the nested image (zend-alloc/sublet, the
# one-operand heap_end(ptr) revision), its SDK given the Full arm's flags through CAPSTONE_SDK_EXTRA_CODEGEN, llvm-c9.
# The image bakes mode 6 as its default; PHP_CAP_MODE in the environment overrides it, so the Table 3 arms are mode 4
# (blocks returned to mallocng, a SHRINKed copy handed over) and mode 6 (a CDERIVE child ended at efree) of this one
# image, as the lane's P1 row. The image is scanned. Refuses an existing output.
main() {
set -u
source <hdd>/capstone/nested/b5b2/env.sh
local T=$B5/wt-trap OUT=$B5/php/nested
[ -e $OUT ] && { echo "$OUT exists: stop"; return 1; }
mkdir -p $B5/php
export CAPSTONE_REPO_ROOT=$T CAPSTONE_TMP_ROOT=$B5/tmp JOBS=11 CAPSTONE_SDK_EXTRA_CODEGEN="$FULLF_EQ"
export CAPSTONE_LLVM_BUILD_DIR=<hdd>/capstone/llvm-c9 CAPSTONE_CLANG=<hdd>/capstone/llvm-c9/bin/clang
export CAPSTONE_LD_LLD=<hdd>/capstone/llvm-c9/bin/ld.lld
echo "== nested $(date +%T)"
CAPSTONE_VIRTUAL_LIFETIMES=1 $PIN bash $T/capstone/ports/common/application/build-virtual.sh php $OUT > $B5/php/nested.log 2>&1 \
  || { echo "php build failed"; tail -20 $B5/php/nested.log; return 1; }
tail -3 $B5/php/nested.log
local img; img=$(find $OUT -name '*.dom' -path '*image*' | head -1); echo "image $img"
[ -n "$img" ] && { sha256sum $img; python3 $SCAN $img > $B5/php/nested.scan 2>&1; echo "scan rc=$? $(tail -1 $B5/php/nested.scan | cut -c1-220)"; command grep -a -c ZEND_CAP_MODE_DEFAULTED $img; }
echo "== done $(date +%T)"
}
main "$@"; exit
