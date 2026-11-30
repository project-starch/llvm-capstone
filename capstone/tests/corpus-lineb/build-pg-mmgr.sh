#!/bin/bash
# build-pg-mmgr.sh (nested lane, 2026-12-01): PostgreSQL 17.0 memory-context mmgr-repros (5 cases, each with its safe
# -control variant, and the corpus controls) for B5b-2's trap route, both arms, with the port's capstone-application preset (ports/postgres/memory-contexts,
# b5b2/wt-trap) on the corpus SDK (corpus/php/vr/sdk). virtual-malloc = patches 0001-0002; virtual-pg-pools =
# -DPG_SUBLET=ON (adds 0003). The pinned 17.0 archive is fetched by the port into PG_WORK (sha256-checked). Every image scanned (scan_illegal.py) and checked for trap_altstack. Refuses an
# existing output.
main() {
set -u
for v in $(env | sed -n 's/^\(CAPSTONE_[A-Z0-9_]*\)=.*/\1/p'); do unset "$v"; done
W=<hdd>/capstone/nested/b5b2/wt-trap; O=<hdd>/capstone/nested/b5b2/corpus/pgmm
SDK=<hdd>/capstone/nested/b5b2/corpus/php/vr/sdk; L=<hdd>/capstone/llvm-c9/bin
SCAN=<hdd>/capstone/nested/b5b2/scan_illegal.py; P=$W/capstone/ports/postgres/memory-contexts; R=$W/capstone/bug-corpora/postgres/mmgr-repros
export CAPSTONE_REPO_ROOT=$W RUNTIME_REPO=$W CAPSTONE_LLVM_BIN=$L CAPSTONE_CLANG=$L/clang CAPSTONE_LD_LLD=$L/ld.lld
[ -e $O ] && { echo "$O exists: stop"; exit 1; }
mkdir -p $O || exit 1
for arm in malloc:OFF pools:ON; do
  n=${arm%%:*}; s=${arm#*:}
  for set in corpus:$R ctl:$R/controls; do
    k=${set%%:*}; dir=${set#*:}; B=$O/$n-$k
    echo "== $n $k $(date +%T)"
    taskset -c 16-27 cmake --preset capstone-application -S $P -B $B -DCAPSTONE_SDK=$SDK -DCAPSTONE_LLVM_BUILD_DIR=<hdd>/capstone/llvm-c9 -DPG_SUBLET=$s -DPG_CORPUS_DIR=$dir -DPG_WORK=$O/work \
      > $O/$n-$k.cfg.log 2>&1 || { echo "configure failed"; tail -20 $O/$n-$k.cfg.log; exit 1; }
    taskset -c 16-27 cmake --build $B -j12 > $O/$n-$k.build.log 2>&1 || { echo "build failed"; tail -20 $O/$n-$k.build.log; exit 1; }
  done
done
for B in $O/*-corpus $O/*-ctl; do
  bad=0 notrap=0 k=0
  for d in $(find $B/bin -maxdepth 1 -type f -perm -u+x | sort); do
    k=$((k+1)); rc=0; python3 $SCAN $d > $d.scan 2>&1 || rc=$?
    [ $rc = 0 ] || { bad=$((bad+1)); echo "  ILLEGAL rc=$rc $(basename $d): $(head -c 160 $d.scan)"; }
    $L/llvm-nm $d > $d.nm 2>/dev/null; command grep -aq ' trap_altstack$' $d.nm || notrap=$((notrap+1))
  done
  echo "$(basename $B): $k images, $bad not clean, $notrap without trap_altstack"
done
echo PGMM-BUILD-DONE $(date +%T)
}
main "$@"; exit
