#!/bin/bash
# build-php-lpf.sh v3 (nested lane, 2026-12-14): Table 3's PHP image on the Optimized footing. build-php.sh ran the trap tree's
# build-virtual.sh php with CAPSTONE_VIRTUAL_LIFETIMES=1 and the SDK's codegen given the Full flags. This runs that driver's
# php steps from the lp64d runtime tree c4/wt-lp64d (read only, no bytecode written; its php port and build-virtual.sh equal
# wt-trap's), in order: musl prepared, runtime/virtual/build-sdk.sh into OUT/sdk-build (OUT/sdk links to it),
# prepare-sources.sh, then the port's build-virtual.sh realphp with PHP_VIRTUAL_OUT=OUT. Changes:
#  - CAPSTONE_VIRTUAL_FLOAT_ABI=lp64d, llvm-parity, and the SDK's codegen given LPF's four target features (joined -Xclang=
#    form) and the LPF arm's flags, as build-cpython-lpf.sh;
#  - the port prepares its musl in a cache of its own (OUT/musl-source), not the driver's: the tree's prepare-musl-capstone.sh
#    is not idempotent with its stacked mallocng patches 0012-0014 (0012 no longer reverses once 0013 is in), so the
#    driver's second prepare in one cache fails (v1, attic/). v2 (attic/) used t3lpf/sdk, which has no fork for PHP's TUs.
# The arm: PHP_REALPHP_ALLOC=nested, PHP_REALPHP_DEFAULT_MODE=6; Table 3's arms are modes 4 and 6 of this image by
# PHP_CAP_MODE. Refuses an existing output.
main() {
set -u
source <hdd>/capstone/nested/t3lpf/env.sh
local W=<hdd>/capstone/c4/wt-lp64d OUT=$TL/php/nested MUSL
[ -e $OUT ] && { echo "$OUT exists: stop"; return 1; }
mkdir -p $OUT $TL/tmp
export CAPSTONE_REPO_ROOT=$W CAPSTONE_TMP_ROOT=$TL/tmp JOBS=11 PYTHONDONTWRITEBYTECODE=1 CAPSTONE_APPLICATION_PROFILE=virtual
export CAPSTONE_VIRTUAL_FLOAT_ABI=lp64d MUSL_ARCHIVE=<hdd>/capstone/dlpre-val/tmp-tip/musl-src/musl-1.2.5.tar.gz
export CAPSTONE_SDK_EXTRA_CODEGEN="-Xclang=-target-feature -Xclang=+relax -Xclang=-target-feature -Xclang=+c -Xclang=-target-feature -Xclang=+cap-base-rvc -Xclang=-target-feature -Xclang=+cap-auipcgp $FULLF_EQ"
export CAPSTONE_LLVM_BUILD_DIR=<hdd>/capstone/llvm-parity CAPSTONE_CLANG=<hdd>/capstone/llvm-parity/bin/clang
export CAPSTONE_LD_LLD=<hdd>/capstone/llvm-parity/bin/ld.lld
export PHP_REALPHP_ALLOC=nested PHP_REALPHP_DEFAULT_MODE=6
echo "== nested $(date +%T) tree $(git -C $W rev-parse --short=12 HEAD) dirty $(git -C $W status --porcelain | wc -l)"
{ set -e
  mkdir -p $OUT/musl-src $OUT/musl-source
  MUSL=$(MUSL_CACHE_ROOT=$OUT/musl-src bash $W/capstone/ports/musl-capstone/prepare-musl-capstone.sh | tail -1)
  MUSL_CACHE_ROOT=$OUT/musl-src $PIN bash $W/capstone/runtime/virtual/build-sdk.sh $OUT/sdk-build $MUSL
  ln -sfn $OUT/sdk-build/sdk $OUT/sdk
  PHP_SRC=$(bash $W/capstone/ports/php/app/prepare-sources.sh $OUT/source | tail -1); export PHP_SRC PHP_VIRTUAL_OUT=$OUT
  MUSL_CACHE_ROOT=$OUT/musl-source $PIN bash $W/capstone/ports/php/app/build-virtual.sh realphp
} > $TL/php/nested.log 2>&1 || { echo "php build failed"; tail -20 $TL/php/nested.log; return 1; }
tail -3 $TL/php/nested.log
local img=$OUT/realphp/php-real-nested.dom; echo "image $img"
[ -e "$img" ] && { sha256sum $img; python3 $SCAN $img > $TL/php/nested.scan 2>&1; echo "scan rc=$? $(tail -1 $TL/php/nested.scan | cut -c1-220)"; command grep -a -c ZEND_CAP_MODE_DEFAULTED $img; }
python3 -c "import json;print('sdk codegen tail', json.load(open('$OUT/sdk/sdk.json'))['codegen'][-22:])"
echo "tree dirty after: $(git -C $W status --porcelain | wc -l)"
echo "== done $(date +%T)"
}
main "$@"; exit
