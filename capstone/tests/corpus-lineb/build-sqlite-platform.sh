#!/bin/bash
# build-sqlite-platform.sh (nested lane, 2026-12-01): SQLite engine-repros' third arm, virtual-platform (run-virtual.py
# BUILD_ARM "platform": no memsys5, every allocation virtual mallocng), the paper's "17 control runs" (its 19 temporal
# cases with the system allocator in place of memsys5). build-sqlite.sh's recipe unchanged (b5b2/wt-trap's
# build-virtual.py, the same amalgamation, full tree, compiler and corpus SDK) with no arm flag and the arm's two controls
# (controls/control_uaf_malloc.c, control_bounds_malloc.c, as run-virtual.py's header declares). Every image scanned
# (scan_illegal.py) and checked for trap_altstack. Refuses an existing output.
main() {
set -u
for v in $(env | sed -n 's/^\(CAPSTONE_[A-Z0-9_]*\)=.*/\1/p'); do unset "$v"; done
W=<hdd>/capstone/nested/b5b2/wt-trap; O=<hdd>/capstone/nested/b5b2/corpus/sqlite-platform
SDK=<hdd>/capstone/nested/b5b2/corpus/php/vr/sdk
AM=<hdd>/capstone/nested/st1/src; EXT=<hdd>/capstone/nested/b5b2/corpus/dl-sqlite/x/sqlite-src-3220000
B=$W/capstone/ports/sqlite/repro322/build-virtual.py; C=$W/capstone/bug-corpora/sqlite/engine-repros/controls
L=<hdd>/capstone/llvm-c9/bin; SCAN=<hdd>/capstone/nested/b5b2/scan_illegal.py
export CAPSTONE_REPO_ROOT=$W RUNTIME_REPO=$W CAPSTONE_LLVM_BIN=$L CAPSTONE_CLANG=$L/clang CAPSTONE_LD_LLD=$L/ld.lld
[ -e $O ] && { echo "$O exists: stop"; exit 1; }
mkdir -p $O || exit 1
$L/clang --version | head -1
echo "sdk $(sha256sum $SDK/sdk.json | cut -c1-16) nobuiltin $(grep -c fno-builtin $SDK/sdk.json) amalgamation $(sha256sum $AM/sqlite3.c | cut -c1-16)"
echo "== platform $(date +%T)"
taskset -c 16-27 python3 $B --sdk $SDK --amalgamation $AM --out $O/platform --ext-src $EXT \
  --observe $C/control_uaf_malloc.c --observe $C/control_bounds_malloc.c > $O/platform.log 2>&1 || { echo "build failed"; tail -20 $O/platform.log; exit 1; }
tail -3 $O/platform.log
bad=0 notrap=0 k=0
for d in $O/platform/*.dom; do
  k=$((k+1)); rc=0; python3 $SCAN $d > $d.scan 2>&1 || rc=$?
  [ $rc = 0 ] || { bad=$((bad+1)); echo "  ILLEGAL rc=$rc $(basename $d): $(head -c 160 $d.scan)"; }
  $L/llvm-nm $d > $d.nm 2>/dev/null; command grep -aq ' trap_altstack$' $d.nm || notrap=$((notrap+1))
done
echo "  platform: $k images, $bad not clean, $notrap without trap_altstack"
echo SQLITE-BUILD-DONE $(date +%T)
}
main "$@"; exit
