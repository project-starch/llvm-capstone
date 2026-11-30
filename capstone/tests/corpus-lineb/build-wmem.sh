#!/bin/bash
# build-wmem.sh (nested lane, 2026-12-01): Wireshark's wmem-repros corpus (14 temporal + 9 spatial cases, and its
# controls) for B5b-2's trap route, both arms, with the port's own capstone-application preset (ports/wireshark/wmem,
# b5b2/wt-trap) on the corpus SDK (corpus/php/vr/sdk). virtual-malloc = wmem as released; virtual-nested-pools =
# -DWM_SUBLET=ON (patch 0001). Every image scanned (scan_illegal.py) and checked for trap_altstack. Refuses an
# existing output.
main() {
set -u
for v in $(env | sed -n 's/^\(CAPSTONE_[A-Z0-9_]*\)=.*/\1/p'); do unset "$v"; done
W=<hdd>/capstone/nested/b5b2/wt-trap; O=<hdd>/capstone/nested/b5b2/corpus/wmem
SDK=<hdd>/capstone/nested/b5b2/corpus/php/vr/sdk; L=<hdd>/capstone/llvm-c9/bin
SCAN=<hdd>/capstone/nested/b5b2/scan_illegal.py; P=$W/capstone/ports/wireshark/wmem; R=$W/capstone/bug-corpora/wireshark/wmem-repros
export CAPSTONE_REPO_ROOT=$W RUNTIME_REPO=$W CAPSTONE_LLVM_BIN=$L CAPSTONE_CLANG=$L/clang CAPSTONE_LD_LLD=$L/ld.lld
[ -e $O ] && { echo "$O exists: stop"; exit 1; }
mkdir -p $O || exit 1
for arm in malloc:OFF pools:ON; do
  n=${arm%%:*}; s=${arm#*:}
  for set in corpus:$R ctl:$R/controls; do
    k=${set%%:*}; dir=${set#*:}; B=$O/$n-$k
    echo "== $n $k $(date +%T)"
    taskset -c 16-27 cmake --preset capstone-application -S $P -B $B -DCAPSTONE_SDK=$SDK -DCAPSTONE_LLVM_BUILD_DIR=<hdd>/capstone/llvm-c9 -DWM_SUBLET=$s -DWM_CORPUS_DIR=$dir \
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
echo WMEM-BUILD-DONE $(date +%T)
}
main "$@"; exit
