#!/bin/bash
# build-pym.sh (nested lane, 2026-12-01): CPython's pymalloc-repros for B5b-2's trap route, both arms, by the corpus's
# own shared/build-cases.sh capstone-application (b5b2/wt-trap; the hosted replay, ports/cpython/pymalloc's
# src/native/main.c around each case's PYC_CASE body), cases and controls (PYC_CASES=controls), on the corpus SDK
# (corpus/php/vr/sdk) with llvm-c9's archiver. The arms are runners/virtual/run-virtual.py's: PYMALLOC_SUBLET OFF
# (virtual-malloc) and ON (virtual-nested-pools, patch 0003). Every program scanned (scan_illegal.py) and checked for
# trap_altstack. Refuses an existing output.
main() {
set -u
for v in $(env | sed -n 's/^\(CAPSTONE_[A-Z0-9_]*\)=.*/\1/p'); do unset "$v"; done
W=<hdd>/capstone/nested/b5b2/wt-trap; O=<hdd>/capstone/nested/b5b2/corpus/pym
export CAPSTONE_SDK=<hdd>/capstone/nested/b5b2/corpus/php/vr/sdk; L=<hdd>/capstone/llvm-c9/bin
SCAN=<hdd>/capstone/nested/b5b2/scan_illegal.py; P=$W/capstone/bug-corpora/cpython/pymalloc-repros
export CAPSTONE_REPO_ROOT=$W RUNTIME_REPO=$W CAPSTONE_LLVM_BIN=$L CAPSTONE_CLANG=$L/clang CAPSTONE_LD_LLD=$L/ld.lld
[ -e $O ] && { echo "$O exists: stop"; exit 1; }
mkdir -p $O || exit 1
X="-DCAPSTONE_LLVM_BUILD_DIR=<hdd>/capstone/llvm-c9"
for spec in malloc:OFF pools:ON; do
  arm=${spec%%:*}; s=${spec#*:}
  for k in corpus ctl; do
    D=$O/$arm-$k; echo "== $arm $k $(date +%T)"
    if [ $k = ctl ]; then cases=$P/controls; else cases=$P; fi
    PYC_CASES=$cases taskset -c 16-27 bash $P/shared/build-cases.sh capstone-application $D $X -DPYMALLOC_SUBLET=$s > $O/$arm-$k.log 2>&1 \
      || { echo "build failed"; tail -15 $O/$arm-$k.log; ls $D/work/*.log 2>/dev/null | tail -1 | xargs tail -15; exit 1; }
    tail -1 $O/$arm-$k.log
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
echo PYM-BUILD-DONE $(date +%T)
}
main "$@"; exit
