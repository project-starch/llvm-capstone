#!/usr/bin/env bash
# stack/build-sdk.sh (nested lane, 2026-12-04): runtime's sdkrep/build.sh recipe (sdk-build-traplean1.sh options, llvm-c9) on a fresh worktree of origin/dev, with libc extra flags -capstone-direct-calls -fjump-tables (STACK_LIBC_FLAGS overrides).
# sdk-build-traplean0.sh (B5T-lean1: runtime/trap-alloc-lean, mallocng 0012-0014 + memset-cap-zero + mapping reuse (CRENEW port); EXTRA_SDK_FLAGS for the reuse controls): the trap-route application SDK for the B5b-2 SPEC images. perf/alean/sdk-build-m13b.sh's recipe
# (the measured Full arm's SDK) on llvm-capstone origin/trap/eval ed8cc375c2b1 (worktree c4/wt-trapsdk), compiled by
# llvm-c9 (clang 29027126f39b, the measured arm's compiler). Dropped: -DCAPSTONE_HEAP_MAPPING_REUSE=ON and
# -DCAPSTONE_MEMSET_CAP_ZERO=ON, which trap/eval does not have (git grep finds neither under runtime/ or ports/).
main() {
  set -eu
  local W=<hdd>/nested/b5b2/stack/wt O=${SDK_OUT:-<hdd>/nested/b5b2/stack/sdk-dcj}
  source $W/capstone/tests/capstone-test-env.sh
  export CAPSTONE_LLVM_BIN=<hdd>/llvm-c9/bin CAPSTONE_LLVM_BUILD_DIR=<hdd>/llvm-c9
  export CAPSTONE_CLANG=$CAPSTONE_LLVM_BIN/clang CAPSTONE_LD_LLD=$CAPSTONE_LLVM_BIN/ld.lld CAPSTONE_REPO_ROOT=$W
  export CAPSTONE_TMP_ROOT=$O/tmp MUSL_CACHE_ROOT=$O/musl-src
  export MUSL_ARCHIVE=<hdd>/dlpre-val/tmp-tip/musl-src/musl-1.2.5.tar.gz JOBS=12
  export MUSL_CAPSTONE_EXTRA_CFLAGS="${STACK_LIBC_FLAGS:--fomit-frame-pointer -mllvm -capstone-direct-calls -fjump-tables}"
  unset CAPSTONE_VIRTUAL_MOVC_KEEP CAPSTONE_SDK_EXTRA_CODEGEN CAPSTONE_SDK_CORPUS
  mkdir -p $O/tmp $O/musl-src
  echo "BEGIN $(date '+%F %T') clang $($CAPSTONE_CLANG --version | head -1) tree $(git -C $W rev-parse HEAD)"
  bash $W/capstone/ports/musl-capstone/prepare-musl-capstone.sh
  bash $W/capstone/runtime/virtual/build-sdk.sh $O/sdk $O/musl-src/musl-1.2.5 \
    -DCAPSTONE_HEAP_LIFETIMES=ON -DCAPSTONE_HEAP_OBJECT_BOUNDS=ON -DCAPSTONE_HEAP_SCRUB_FREE=OFF -DCAPSTONE_MEMSET_CAP_ZERO=ON -DCAPSTONE_HEAP_MAPPING_REUSE=ON ${EXTRA_SDK_FLAGS:-} \
    -DCAPSTONE_MUSL_NATIVE_IO=ON -DCAPSTONE_DOMAIN_FAULT_RECOVERY=OFF \
    -DCAPSTONE_APPLICATION_ARENA_BYTES=67108864 -DCAPSTONE_APPLICATION_CONTEXTS=15 \
    -DCAPSTONE_APPLICATION_CONTEXT_BYTES=65536 -DCAPSTONE_APPLICATION_DATA_BYTES=2097152 \
    -DCAPSTONE_APPLICATION_EXCHANGE_BYTES=262144 -DCAPSTONE_APPLICATION_GRANT_BYTES=0 \
    -DCAPSTONE_APPLICATION_STACK_BYTES=1048576
  echo "END $(date '+%F %T')"
}
main "$@"; exit
