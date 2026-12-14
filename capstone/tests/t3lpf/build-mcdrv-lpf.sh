#!/bin/bash
# build-mcdrv-lpf.sh (nested lane, 2026-12-14): build-mcdrv-trap.sh on the Optimized footing (t3lpf/env.sh: the LPF SDK and flags, llvm-parity tools; the lp64d runtime headers). Its header follows.
# build-mcdrv-trap.sh (nested lane, 2026-11-30): the in-process memcached driver (nested/mc/driver, the lane doc's
# "memcached 1.6.45: in-process mc-crusher mix" row) for B5b-2's trap route, for Table 3: nested/mc/build-mcdrv.sh's
# source list, defines and includes, compiled with the trap SDK and the Full arm's flags (b5b2/env.sh: $CC -O2 $FULLF, as
# build-sqlite.sh) and the trap tree's runtime headers (b5b2/wt-trap, as build-mc.sh's server). Arms: stock = src-stock
# (0001-0005), prot = src-prot (+ 0006 with the lane's Q-15 repair) with -DMC_CAPSTONE_SUBLET and the one-operand shim
# (ports/oneop-shim.h: revoke_child(parent, child) is release(child), as wt-trap's own 0006 writes it; the dev 0006's
# two-operand CREVOKE is illegal on B5b-2, scan ILLEGAL=5 without it). Each image stripped as
# the lane's images are and scanned with scan_illegal.py. Refuses an existing output.
main() {
set -u
source <hdd>/capstone/nested/t3lpf/env.sh
local M=<hdd>/capstone/nested/mc O=$TL/mcdrv RT=$RTINC a
local KS="--strip-all --keep-section=.capstone_virtual --keep-section=.capstone_application --keep-section=.capstone_domreq"
for a in stock prot; do
  local S=$M/src-$a D=$M/driver P=$O/$a
  [ -e $P ] && { echo "$P exists: stop"; return 1; }
  mkdir -p $P
  local SRCS="$D/items_tu.c $S/slabs.c $S/assoc.c $S/hash.c $S/murmur3_hash.c $S/jenkins_hash.c $S/bipbuffer.c $S/cache.c $D/mcdrv.c"
  local DEF="-DNDEBUG -DHAVE_CONFIG_H"; [ $a = prot ] && DEF="$DEF -DMC_CAPSTONE_SUBLET -include $B5/ports/oneop-shim.h"
  $PIN $CC -O2 $FULLF -std=gnu11 $DEF -I $D -I $D/shim -I $S -include $D/drv_pre.h -I $RT -o $P/mcdrv.full.dom $SRCS -lm > $P/build.log 2>&1 \
    || { echo "$a build failed"; tail -8 $P/build.log; return 1; }
  $CAPSTONE_LLVM_BIN/llvm-objcopy $KS $P/mcdrv.full.dom $P/mcdrv.strip.dom || return 1
  python3 $SCAN $P/mcdrv.full.dom > $P/scan.txt 2>&1; echo "$a strip $(sha256sum < $P/mcdrv.strip.dom | cut -c1-16) full $(sha256sum < $P/mcdrv.full.dom | cut -c1-16) scan $(tail -1 $P/scan.txt | cut -c1-200)"
done
echo MCDRV-TRAP-DONE
}
main "$@"; exit
