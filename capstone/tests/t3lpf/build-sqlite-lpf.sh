#!/bin/bash
# build-sqlite-lpf.sh (nested lane, 2026-12-14): build-sqlite.sh on the Optimized footing (t3lpf/env.sh: the LPF SDK and flags). Its header follows.
# build-sqlite.sh (nested lane, 2026-11-25): Fig. 10's one-operand SQLite revision for B5b-2: oneop/fig10/build-sqlite.sh
# with the trap SDK and the Full arm's flags (env.sh) in place of oneop's SDK and -O2 alone. Same amalgamation, patch,
# defines and link; both arms; each image scanned.
main() {
set -u
source <hdd>/capstone/nested/t3lpf/env.sh
local O=<hdd>/capstone/nested/oneop F=<hdd>/capstone/nested/oneop/fig10
local SRC=<hdd>/capstone/nested/st1/src B=$TL/sqlite arm D
[ -e $B ] && { echo "$B exists: stop"; return 1; }
local CONFIG="-DHAVE_MALLOC_H=1 -DHAVE_MALLOC_USABLE_SIZE=1 -DSQLITE_ENABLE_MEMSYS5 -I$O/wt/capstone/runtime/include"
for arm in unprot prot; do
  D=$B/$arm; mkdir -p $D/src || return 1; cp $SRC/sqlite3.c $D/src/sqlite3-capstone.c
  if [ $arm = prot ]; then patch -s -F0 -p1 -d $D/src < $F/patches/sublet-3220000-memsys5.5060011844e.patch || { echo "patch failed"; return 1; }; fi
  $PIN $CC -O2 $FULLF $CONFIG -I$SRC -c $D/src/sqlite3-capstone.c -o $D/sqlite3.o > $D/compile.log 2>&1 || { echo "$arm compile failed"; tail -3 $D/compile.log; return 1; }
  $PIN $CC -O2 $FULLF -I$SRC -DSQLITE_STUDY_ORACLE $SRC/speedtest1.c $D/sqlite3.o -lpthread -ldl -lm -o $D/speedtest1.dom > $D/link.log 2>&1 || { echo "$arm link failed"; tail -3 $D/link.log; return 1; }
  python3 $SCAN $D/speedtest1.dom > $D/scan.txt; echo "$arm scan rc=$? $(cat $D/scan.txt | cut -d: -f2 | cut -c1-140)"
done
sha256sum $B/*/speedtest1.dom $SRC/sqlite3.c $SRC/speedtest1.c $F/patches/sublet-3220000-memsys5.5060011844e.patch
}
main "$@"; exit
