#!/bin/bash
# build-perl.sh (nested lane, 2026-12-04): stock perlbench (B5TL1's own tree, its compile.txt and link.txt, so B5TL1's
# flags) recompiled and relinked with a dev SDK: sdk-arm-<v>/capstone-cc + sdk.json carry B5TL1's codegen with dev's
# archives (stack/sdk-<v>, built by build-sdk.sh from dev a638d7956e6b), dev's link.ld and dev's capstone-cc.
#   perl-dcj   libc with -capstone-direct-calls -fjump-tables (the stacked image)
#   perl-base  the same SDK without the two libc flags (control)
main() {
  set -u
  for v in $(env | sed -n 's/^\(CAPSTONE_[A-Z0-9_]*\)=.*/\1/p'); do unset "$v"; done
  export CAPSTONE_LLVM_BIN=<hdd>/llvm-c9/bin
  local S=<hdd>/nested/b5b2/stack T=<hdd>/perf/cclever/arms/B5TL1
  local OC=<hdd>/llvm-c4/bin/llvm-objcopy SCAN=<hdd>/nested/b5b2/scan_illegal.py
  local KS="--strip-all --keep-section=.capstone_virtual --keep-section=.capstone_application --keep-section=.capstone_domreq"
  local PIN="taskset -c 16-27,48-59 nice -n 10" OLD=$T/sdk/capstone-cc
  mkdir -p $S/exes
  for v in ${VARS:-dcj base}; do
    local D=$S/perl-$v exe=perlbench_r NEW=$S/sdk-arm-$v/capstone-cc
    [ -e $D ] && { echo "$D exists"; return 2; }
    cp -a $T/spec/500.perlbench_r $D && find $D -name '*.o' -type f -delete && rm -f $D/$exe || return 1
    python3 - $D $OLD $NEW <<'PY' || return 1
import sys
d, old, new = sys.argv[1:4]
for f, out in (('compile.txt', 'compile-arm.txt'), ('link.txt', 'link-arm.txt')):
    t = open(f'{d}/{f}').read()
    n = t.count(old)
    assert n > 0 and t.count('capstone-cc') == n, (f, n)
    open(f'{d}/{out}', 'w').write(t.replace(old, new))
    print(out, n, 'compiler references replaced')
PY
    ( cd $D && $PIN xargs -a compile-arm.txt -d '\n' -P 11 -n 1 bash -c '[ -n "$1" ] || exit 0; eval "$1" > /dev/null 2>> compile-arm.err || echo "FAIL $1"' _ > fail )
    [ -s $D/fail ] && { echo "perl-$v COMPILE-FAIL $(wc -l < $D/fail)"; head -c 300 $D/fail; command grep -a error $D/compile-arm.err | head -5; return 1; }
    ( cd $D && $PIN bash -e link-arm.txt > link.log 2>&1 ) || { echo "perl-$v LINK-FAIL"; tail -5 $D/link.log; return 1; }
    cp $D/$exe $S/exes/perl-$v.full && $OC $KS $S/exes/perl-$v.full $S/exes/perl-$v.strip.dom || return 1
    python3 $SCAN $S/exes/perl-$v.full > $S/exes/perl-$v.scan 2>&1; local sc=$?
    echo "perl-$v $(command grep -a -c . $D/compile-arm.txt) compiles; strip $(sha256sum < $S/exes/perl-$v.strip.dom | cut -c1-16) full $(sha256sum < $S/exes/perl-$v.full | cut -c1-16); scan rc=$sc $(tail -1 $S/exes/perl-$v.scan | cut -c1-120)"
  done
  echo PERL-DONE
}
main "$@"; exit
