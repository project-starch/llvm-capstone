#!/usr/bin/env bash
# relink-pol.sh: the placement-policy kit (placement-policy step 2). Six arms from LSHOFFL's objects, every link under
# the candidate policy: the SDK linker script with .text ALIGN(256) SUBALIGN(256) (policy/link.ld, one line from the
# SDK's) and -Wl,--no-relax. POL0 is LSHOFFL's order; POL1/POL2 permute the objects as PL1/PL2 (random.Random(1|2));
# POL3/POL4/POL5 put PL3/PL4/PL5's pad object first (1,040 / 2,064 / 3,088 B). Exes go to perf/cclever/arms/<POL>/exes,
# LSHOFFL's exes copied first, then every relinked exe replaced.
main() {
  set -e
  local H=${CAPSTONE_HDD:?set CAPSTONE_HDD to the HDD's capstone root}; local L=$H/perf/cclever/arms/LSHOFFL P=$H/c4/placement
  export CAPSTONE_LLVM_BIN=$(dirname "$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['cc'])" $L/sdk/sdk.json)")
  unset CAPSTONE_CLANG CAPSTONE_COMPILE_LOG CAPSTONE_SDK
  local pin="taskset -c 16-31,48-63 nice -n 10 ionice -c3"
  for A in POL0:- POL1:- POL2:- POL3:$P/pad.o POL4:$P/pad-PL4.o POL5:$P/pad-PL5.o; do
    local N=${A%%:*} PAD=${A#*:} O=$H/perf/cclever/arms/${A%%:*}
    [ -e $O ] && { echo "$N exists; refusing"; exit 1; }
    mkdir -p $O/exes $O/spec; cp -a $L/exes/. $O/exes/; cp -a $L/sdk $O/sdk
    python3 - $O/sdk/sdk.json $P/policy/link.ld <<'PY'
import json, sys
p, s = sys.argv[1:]; c = json.load(open(p)); c['script'] = s; json.dump(c, open(p, 'w'), indent=2)
PY
    for B in 502.gcc_r 538.imagick_r 500.perlbench_r 544.nab_r; do
      local D=$O/spec/$B; cp -al $L/spec/$B $D
      for e in $(cat $D/exes.txt); do rm -f $D/$e; done
      python3 - "$D" "$N" "$PAD" "$L/sdk/capstone-cc" "$O/sdk/capstone-cc" <<'PY'
import sys, shlex, random, os
d, a, pad, old, new = sys.argv[1:]
out = []
for c in open(d + '/link.txt').read().splitlines():
    w = shlex.split(c)
    assert w[0] == old, w[0]; w[0] = new                     # the arm's own SDK copy, so its script is the policy's
    objs = [i for i, x in enumerate(w) if x.endswith('.o')]
    assert objs, c
    if w[w.index('-o') + 1] in ('cpugcc_r', 'imagick_r', 'perlbench_r', 'nab_r'):
        if a in ('POL1', 'POL2'):
            o = [w[i] for i in objs]; s = list(o); random.Random(int(a[3])).shuffle(s)
            assert sorted(s) == sorted(o) and s != o
            for i, x in zip(objs, s): w[i] = x
        elif pad != '-':
            w.insert(objs[0], pad); w.insert(objs[0], '-Wl,--undefined=__placement_pad')
    w.insert(objs[0], '-Wl,--no-relax')
    out.append(shlex.join(w))
os.unlink(d + '/link.txt')  # a hardlink to LSHOFFL's: never write through it
open(d + '/link.txt', 'w').write('\n'.join(out) + '\n')
PY
      rm -f $D/link.log
      (cd $D && $pin bash -e $D/link.txt > $D/link.log 2>&1) || { echo "$N $B link FAILED: $(tail -c 600 $D/link.log)"; exit 1; }
      for e in $(cat $D/exes.txt); do
        cp $D/$e $O/exes/$e.full && cp $D/$e $O/exes/$e.strip.dom
        $H/llvm-c4/bin/llvm-objcopy --strip-all --keep-section=.capstone_virtual --keep-section=.capstone_application \
          --keep-section=.capstone_domreq $O/exes/$e.strip.dom
        echo "$N $B $e strip.dom $(sha256sum < $O/exes/$e.strip.dom | cut -c1-16) full $(sha256sum < $O/exes/$e.full | cut -c1-16)"
      done
    done
  done
}
main "$@"; exit
