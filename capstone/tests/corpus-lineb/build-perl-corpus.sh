#!/bin/bash
# build-perl-corpus.sh (nested lane, 2026-12-01): Perl 5.36.3 for perl/release-differential on B5b-2's trap route, the
# corpus's two virtual arms (results/2026-10-11-virtual/PREDICTIONS.md): virtual-malloc (PERLD_SUBLET=0) and
# virtual-nested-pools (PERLD_SUBLET=1, SV heads as Sublet lifetimes), by the trap tree's own
# ports/perl/musl/build-perl-domain.sh (b5b2/wt-trap; PERLD_PROFILE=virtual, its default options), on a corpus SDK
# (CAPSTONE_SDK_CORPUS=1, which runtime/virtual/build-sdk.sh passes to the application SDK builder), llvm-c9, JOBS=6.
# The perl and perl-cross tarballs come from the mirrors b5b2/build-perl.sh used. Each image scanned, checked for
# trap_altstack, and the build checked with tools/check-sdk-builtins.py. Refuses an existing output.
main() {
set -u
for v in $(env | sed -n 's/^\(CAPSTONE_[A-Z0-9_]*\)=.*/\1/p'); do unset "$v"; done
local B5=<hdd>/capstone/nested/b5b2 T=<hdd>/capstone/nested/b5b2/wt-trap O=<hdd>/capstone/nested/b5b2/corpus/perl
local L=<hdd>/capstone/llvm-c9/bin
[ -e $O ] && { echo "$O exists: stop"; return 1; }
mkdir -p $O $B5/tmp
export CAPSTONE_REPO_ROOT=$T RUNTIME_REPO=$T CAPSTONE_TMP_ROOT=$B5/tmp JOBS=6 CAPSTONE_SDK_CORPUS=1
export PERL_MIRROR=<hdd>/capstone/nested/perl/mirror
export PERL_CROSS_MIRROR=<hdd>/capstone/offload-2026-10-10/tmp-capstone/wtgate-perl-change/src/perl-cross
export CAPSTONE_LLVM_BUILD_DIR=<hdd>/capstone/llvm-c9 CAPSTONE_CLANG=$L/clang CAPSTONE_LD_LLD=$L/ld.lld CAPSTONE_LLVM_BIN=$L
for arm in malloc:0 pools:1; do
  local n=${arm%%:*} s=${arm#*:}
  echo "== $n (PERLD_SUBLET=$s) $(date +%T)"
  ( export PERLD_ROOT=$O/$n PERLD_PROFILE=virtual PERLD_SUBLET=$s
    taskset -c 16-27 nice -n 10 bash $T/capstone/ports/perl/musl/build-perl-domain.sh ) > $O/$n.log 2>&1 \
    || { echo "$n build failed"; tail -15 $O/$n.log; return 1; }
  local d=$O/$n/src/perl-5.36.3/perl rc=0
  python3 $B5/scan_illegal.py $d > $O/$n.scan 2>&1 || rc=$?
  echo "  scan rc=$rc $(head -c 220 $O/$n.scan)"
  $L/llvm-nm $d 2>/dev/null | command grep -ac ' trap_altstack$' | sed 's/^/  trap_altstack: /'
  python3 $T/capstone/bug-corpora/tools/check-sdk-builtins.py $O/$n 2>&1 | head -2
done
echo PERL-CORPUS-BUILD-DONE $(date +%T)
}
main "$@"; exit
