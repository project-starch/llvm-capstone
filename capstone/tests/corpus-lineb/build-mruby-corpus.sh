#!/bin/bash
# build-mruby-corpus.sh (nested lane, 2026-12-01): mruby 4.0.0-rc2 for mruby/release-differential on B5b-2's trap
# route, the corpus's two virtual arms (results/2026-10-11-virtual): virtual-malloc (stock) and virtual-nested-pools
# (MRBD_SUBLET=1, patch 0008), by the trap tree's own ports/mruby/app/build-mruby-domain.sh (b5b2/wt-trap; MRBD_PIN
# 4.0.0-rc2, its other options default) with MRBD_SDK = a copy of the corpus SDK corpus/php/vr/sdk (virtual, mallocng,
# -fno-builtin; build-mruby-domain.sh writes spawn-shell.o into the SDK directory, so each arm gets its own copy), then
# probe/build-capi.sh for the C-API driver cases against the same build. mruby cloned from the lane's local clone (as
# b5b2/build-mruby.sh). Each image scanned, checked for trap_altstack, and checked with tools/check-sdk-builtins.py.
# Refuses an existing output.
main() {
set -u
for v in $(env | sed -n 's/^\(CAPSTONE_[A-Z0-9_]*\)=.*/\1/p'); do unset "$v"; done
local B5=<hdd>/capstone/nested/b5b2 T=<hdd>/capstone/nested/b5b2/wt-trap O=<hdd>/capstone/nested/b5b2/corpus/mruby
local L=<hdd>/capstone/llvm-c9/bin SDK0=<hdd>/capstone/nested/b5b2/corpus/php/vr/sdk
local P=$T/capstone/bug-corpora/mruby/release-differential/probe
[ -e $O ] && { echo "$O exists: stop"; return 1; }
mkdir -p $O $B5/tmp
export CAPSTONE_REPO_ROOT=$T RUNTIME_REPO=$T CAPSTONE_TMP_ROOT=$B5/tmp
export CAPSTONE_LLVM_BUILD_DIR=<hdd>/capstone/llvm-c9 CAPSTONE_CLANG=$L/clang CAPSTONE_LD_LLD=$L/ld.lld CAPSTONE_LLVM_BIN=$L
for arm in malloc:0 pools:1; do
  local n=${arm%%:*} s=${arm#*:}
  cp -a $SDK0 $O/sdk-$n
  echo "== $n (MRBD_SUBLET=$s) $(date +%T)"
  ( export MRBD_ROOT=$O/$n MRBD_SDK=$O/sdk-$n MRBD_PIN=4.0.0-rc2 \
      MRUBY_MIRROR=<hdd>/capstone/nested/oneop/fig10/mruby/prot/source/src/mruby
    [ $s = 1 ] && export MRBD_SUBLET=1
    taskset -c 16-27 nice -n 10 bash $T/capstone/ports/mruby/app/build-mruby-domain.sh ) > $O/$n.log 2>&1 \
    || { echo "$n build failed"; tail -15 $O/$n.log; return 1; }
  taskset -c 16-27 bash $P/build-capi.sh $O/$n/src/mruby $O/sdk-$n $O/$n/capi > $O/$n-capi.log 2>&1 \
    || { echo "$n capi build failed"; tail -10 $O/$n-capi.log; return 1; }
  local d; d=$(find $O/$n -name 'mruby.dom' -path '*/bin/*' | head -1); [ -n "$d" ] || d=$(find $O/$n -path '*/bin/mruby' | head -1)
  echo "  image $d"
  local rc=0; python3 $B5/scan_illegal.py $d > $O/$n.scan 2>&1 || rc=$?
  echo "  scan rc=$rc $(head -c 220 $O/$n.scan)"
  $L/llvm-nm $d 2>/dev/null | command grep -ac ' trap_altstack$' | sed 's/^/  trap_altstack: /'
  ls $O/$n/capi | sed 's/^/  capi: /'
  python3 $T/capstone/bug-corpora/tools/check-sdk-builtins.py $O/sdk-$n 2>&1 | head -2
done
echo MRUBY-CORPUS-BUILD-DONE $(date +%T)
}
main "$@"; exit
