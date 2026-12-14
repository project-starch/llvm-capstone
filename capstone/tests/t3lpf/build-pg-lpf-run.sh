#!/usr/bin/env bash
# build-pg-lpf-run.sh (nested lane, 2026-12-14): build-pg-t3-run.sh on the Optimized footing: roots under t3lpf/pg, build-pg-lpf.sh,
# llvm-parity; the harness patch and shims are b5b2/pg's. Run with PGT3_TAG=t3b PGT3_SHIM=<b5b2/pg>/pg-trap-shims.c, as Table 3's
# images (t3b) were. Its header follows.
# build-pg-t3-run.sh (nested lane, 2026-11-30): both arms of Table 3's PostgreSQL on the trap route, by build-pg-t3.sh,
# with image set 10's settings (nested/pg/build.sh's exports, -O2) and its harness and nested inputs:
# pg-17.5-native-route-harness.patch d5243294, harness-src/pg-native-shims.c e7d3f31a, the Q-15 0003 657c0e1f with
# q15/include. Roots b5b2/pg/<PGT3_TAG, default t3>-none and -sublet; refuses an existing root. PGT3_SHIM replaces
# the harness object and the harness patch (t3b: pg-trap-shims.c, the native shims plus pgt_mmap (anonymous
# MAP_SHARED as private) and pgt_shm* (SysV shm in the process), with pg-17.5-trap-route-harness.patch).
main() {
  set -u
  local G=<hdd>/capstone/nested/t3lpf/pg T=<hdd>/capstone/nested/b5b2/pg N=<hdd>/capstone/nested/pg
  export CAPSTONE_LLVM_BUILD_DIR=<hdd>/capstone/llvm-parity CAPSTONE_LLVM_BIN=<hdd>/capstone/llvm-parity/bin CAPSTONE_REPO_ROOT=<hdd>/capstone/wt-nested CAPSTONE_TMP_ROOT=$G/tmp JOBS=12 CAPSTONE_APPLICATION_PROFILE=virtual PGSU_OPT_LEVEL=-O2
  export PG_HARNESS_PATCH=$N/harness-patches/pg-17.5-native-route-harness.patch PG_HARNESS_SHIM=${PGT3_SHIM:-$N/harness-src/pg-native-shims.c}
  export PG_NESTED_PATCH=$N/q15/postgresql-17.0-0003-memory-contexts-sublet-lifetimes.patch PG_NESTED_INC=$N/q15/include
  # t3b: the trap SDK's runtime defines mmap and the four shm calls strongly in one member (runtime/virtual/mapping.c,
  # shm* answer ENOSYS) and capstone-cc refuses --allow-multiple-definition, so the trap shims are pgt_* functions
  # and the harness patch is the native one plus #defines in sysv_shmem.c and dsm_impl.c that call them.
  [ -n "${PGT3_SHIM:-}" ] && export PG_HARNESS_PATCH=$T/pg-17.5-trap-route-harness.patch
  mkdir -p $G/tmp
  for a in none sublet; do
    local R=$G/${PGT3_TAG:-t3}-$a; [ -e $R ] && { echo "STOP $R exists"; return 2; }
    mkdir -p $R/musl-src && cp -a $N/10-$a/musl-src/musl-1.2.5.tar.gz $R/musl-src/
    echo "BEGIN ${PGT3_TAG:-t3}-$a $(date +%T)"
    PG_SU_ROOT=$R PGSU_NESTED=$a bash $G/build-pg-lpf.sh $N/tmp/pg-src/postgresql-17.5.tar.bz2 > $G/${PGT3_TAG:-t3}-$a.log 2>&1
    echo "END ${PGT3_TAG:-t3}-$a rc=$? $(date +%T)"
  done
  echo PG-T3-BUILD-DONE
}
main "$@"; exit $?
