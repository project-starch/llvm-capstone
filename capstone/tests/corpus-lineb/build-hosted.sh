#!/bin/bash
# build-hosted.sh (nested lane, 2026-12-01): FFmpeg's pool-repros and memcached's allocator-repros for B5b-2's trap
# route, both arms, by each corpus's own shared/build-cases.sh capstone-application (b5b2/wt-trap) and its controls'
# controls/virtual/shared/build-cases.sh, on the corpus SDK (corpus/php/vr/sdk), with llvm-c9's archiver. The arms'
# options are run-virtual-cases.py HOSTED's: pool-repros FFPOOL_SUBLET OFF/ON; allocator-repros MCP_STOCK_MALLOC=ON
# MCP_SUBLET=OFF / MCP_SUBLET=ON MCP_STOCK_MALLOC=OFF. Every program scanned (scan_illegal.py) and checked for
# trap_altstack. Refuses an existing output.
main() {
set -u
for v in $(env | sed -n 's/^\(CAPSTONE_[A-Z0-9_]*\)=.*/\1/p'); do unset "$v"; done
W=<hdd>/capstone/nested/b5b2/wt-trap; O=<hdd>/capstone/nested/b5b2/corpus/hosted
export CAPSTONE_SDK=<hdd>/capstone/nested/b5b2/corpus/php/vr/sdk; L=<hdd>/capstone/llvm-c9/bin
SCAN=<hdd>/capstone/nested/b5b2/scan_illegal.py; B=$W/capstone/bug-corpora
export CAPSTONE_REPO_ROOT=$W RUNTIME_REPO=$W CAPSTONE_LLVM_BIN=$L CAPSTONE_CLANG=$L/clang CAPSTONE_LD_LLD=$L/ld.lld
[ -e $O ] && { echo "$O exists: stop"; exit 1; }
mkdir -p $O || exit 1
X="-DCAPSTONE_LLVM_BUILD_DIR=<hdd>/capstone/llvm-c9"
for spec in "pool:ffmpeg/pool-repros:malloc:-DFFPOOL_SUBLET=OFF" "pool:ffmpeg/pool-repros:pools:-DFFPOOL_SUBLET=ON" \
            "mc:memcached/allocator-repros:malloc:-DMCP_STOCK_MALLOC=ON -DMCP_SUBLET=OFF" \
            "mc:memcached/allocator-repros:pools:-DMCP_SUBLET=ON -DMCP_STOCK_MALLOC=OFF"; do
  IFS=: read -r tag corpus arm opts <<< "$spec"
  for set in corpus:$B/$corpus/shared ctl:$B/$corpus/controls/virtual/shared; do
    k=${set%%:*}; sh=${set#*:}; D=$O/$tag-$arm-$k
    echo "== $tag $arm $k $(date +%T)"
    taskset -c 16-27 bash $sh/build-cases.sh capstone-application $D $X $opts > $O/$tag-$arm-$k.log 2>&1 \
      || { echo "build failed"; tail -15 $O/$tag-$arm-$k.log; tail -15 $D/work/port.log 2>/dev/null; exit 1; }
    tail -1 $O/$tag-$arm-$k.log
  done
done
for D in $O/*-corpus $O/*-ctl; do
  bad=0 notrap=0 k=0
  for d in $(find $D/bin -maxdepth 1 -type f -perm -u+x | sort); do
    k=$((k+1)); rc=0; python3 $SCAN $d > $d.scan 2>&1 || rc=$?
    [ $rc = 0 ] || { bad=$((bad+1)); echo "  ILLEGAL rc=$rc $(basename $d): $(head -c 160 $d.scan)"; }
    $L/llvm-nm $d > $d.nm 2>/dev/null; command grep -aq ' trap_altstack$' $d.nm || notrap=$((notrap+1))
  done
  echo "$(basename $D): $k images, $bad not clean, $notrap without trap_altstack"
done
echo HOSTED-BUILD-DONE $(date +%T)
}
main "$@"; exit
