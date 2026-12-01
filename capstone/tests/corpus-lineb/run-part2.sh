#!/bin/bash
# run-part2.sh (nested lane, 2026-12-01): part 2's twins and readings, detached so they finish whatever happens to the
# session that queued them. For each of lb3..lb6: wait for its twin (twin-plain.sh, already queued on the global QEMU
# lock) to print TWIN-DONE; if no process of that twin is alive and it never finished, park the partial directory in
# attic/ and boot it again (twin-plain.sh refuses an existing directory, so a second launcher cannot double-boot it).
# Then read every capture with lineb-cases.py into part2/, run battery-2.py, and write part2/PART2-DONE.
main() {
cd <hdd>/capstone/nested/b5b2/corpus || exit 1
mkdir -p part2
local N
alive() { pgrep -f "twin-$1/boot.py" >/dev/null || pgrep -f "twin-plain.sh $1 " >/dev/null; }
for N in lb3 lb4 lb5 lb6; do
  while ! grep -q TWIN-DONE twin-$N.out 2>/dev/null; do
    if ! alive $N && ! grep -q TWIN-DONE twin-$N.out 2>/dev/null; then
      sleep 60; alive $N && continue
      echo "$(date '+%F %T') $N: no live twin and no TWIN-DONE: booting it again" >> part2/run.log
      [ -e twin-$N ] && mv twin-$N attic/twin-$N-orphan-$(date +%H%M%S)
      [ -e twin-$N.out ] && mv twin-$N.out attic/twin-$N.out-orphan-$(date +%H%M%S)
      bash twin-plain.sh $N ovl-$N > twin-$N.out 2>&1
    fi
    sleep 30
  done
  echo "$(date '+%F %T') $N: $(tail -1 twin-$N.out) $(tr '\n' ' ' < twin-$N/lock.log)" >> part2/run.log
done
python3 lineb-cases.py read twin-lb3/boot.log lb2/sq-platform lb2/pym-malloc lb2/pym-pools lb2/sq-pools lb2/sq-malloc --json part2/lb3.json > part2/lb3.txt 2>&1; echo "lb3 read rc=$?" >> part2/run.log
python3 lineb-cases.py read twin-lb4/boot.log lb2/abr-malloc --json part2/lb4.json > part2/lb4.txt 2>&1; echo "lb4 read rc=$?" >> part2/run.log
python3 lineb-cases.py read twin-lb5/boot.log lb2/mr-malloc lb2/mr-pools lb2/pl-malloc lb2/pl-pools --json part2/lb5.json > part2/lb5.txt 2>&1; echo "lb5 read rc=$?" >> part2/run.log
python3 lineb-cases.py juliet-read twin-lb6/boot.log juliet/stage-census juliet/stage-seeded --manifest juliet/temporal.json --juliet juliet/src/C --out part2/juliet > part2/lb6.txt 2>&1; echo "lb6 read rc=$?" >> part2/run.log
python3 battery-2.py part2/battery > part2/battery.txt 2>&1; echo "battery rc=$?" >> part2/run.log
python3 - > part2/stage-times.txt 2>&1 <<'PY'
import re
for n in ('lb3', 'lb4', 'lb5', 'lb6'):
    t = open(f'twin-{n}/boot.log', errors='replace').read().replace('\r', '')
    lk = open(f'twin-{n}/lock.log').read()
    print(f'== twin-{n}: {lk.strip()}')
    for m in re.finditer(r'^@@QSTEP-BEGIN (\S+)$(.*?)^@@QSTEP-END \1 rc=(\d+)$', t, re.M | re.S):
        body = m.group(2); ts = [float(x) for x in re.findall(r'^\[\s*(\d+\.\d+)\]', body, re.M)]
        lab = re.search(r'@@CORPUS-STAGE (\S+)', body)
        print(f'{m.group(1)} {lab.group(1) if lab else "?"} rc={m.group(3)} kernel-timestamp span {(ts[-1] - ts[0]) if len(ts) > 1 else 0:.1f} s over {len(ts)} lines')
PY
touch part2/PART2-DONE
}
main "$@"; exit
