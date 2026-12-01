#!/bin/bash
# build-juliet.sh (nested lane, 2026-12-01): Juliet's temporal set for B5b-2's trap route, as these commands ran by hand
# at 12:26-12:28 +08 (written down here afterwards, unchanged): the archive the vp2 run fetched (juliet-vp2/src), copied
# and checked by the corpus's own fetch-juliet.sh (pinned sha256, extracted afresh); select.py --set temporal (366 cases);
# build.py census and --seeded on the corpus SDK (corpus/php/vr/sdk), --jobs 4; juliet-timeout from the corpus's
# source with the guest's cross gcc (static). Then lineb-cases.py juliet-stage for each build. Refuses an existing output.
main() {
set -eu
for v in $(env | sed -n 's/^\(CAPSTONE_[A-Z0-9_]*\)=.*/\1/p'); do unset "$v"; done
local J=<hdd>/capstone/nested/b5b2/corpus/juliet W=<hdd>/capstone/nested/b5b2/wt-trap/capstone/bug-corpora/juliet
local S=<hdd>/capstone/nested/b5b2/corpus/php/vr/sdk C=<hdd>/capstone/nested/b5b2/corpus
local X=<repo>/capstone/caplifive-system/sw/buildroot/build/host/bin/riscv64-buildroot-linux-gnu-gcc
[ -e $J ] && { echo "$J exists: stop"; return 1; }
mkdir -p $J/src && cp <hdd>/capstone/juliet-vp2/src/juliet-1.3.zip $J/src/
bash $W/fetch-juliet.sh $J/src > $J/fetch.log 2>&1
python3 $W/select.py --juliet $J/src/C --set temporal --out $J/temporal.json > $J/select.log 2>&1
export CAPSTONE_LLVM_BIN=<hdd>/capstone/llvm-c9/bin
cd $J
taskset -c 16-27 nice -n 10 python3 $W/build.py --manifest temporal.json --juliet src/C --sdk $S --out build-temporal --jobs 4 > build-temporal.log 2>&1
taskset -c 16-27 nice -n 10 python3 $W/build.py --manifest temporal.json --juliet src/C --sdk $S --out build-seeded --jobs 4 --seeded > build-seeded.log 2>&1
$X -O2 -static -Wall -Wextra -Werror $W/juliet-timeout.c -o juliet-timeout
python3 $C/lineb-cases.py juliet-stage --build build-temporal --helper juliet-timeout --label jul-census --out stage-census
python3 $C/lineb-cases.py juliet-stage --build build-seeded --helper juliet-timeout --label jul-seeded --out stage-seeded
}
main "$@"; exit
