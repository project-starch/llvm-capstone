#!/bin/bash
# run-closure-ab.sh (nested lane, 2026-12-01): the board-closure A/B twins, detached. twin-lb4c (ovl-lb4c: lb4 with
# CPython's board stdlib closure) and twin-lb5c (ovl-lb5c: lb5 with perl's board lib closure), each through
# twin-plain.sh as lb4/lb5 ran, then each read by lineb-cases.v7.py into part2c/. Writes part2c/AB-DONE.
main() {
cd <hdd>/capstone/nested/b5b2/corpus || exit 1
mkdir -p part2c
bash twin-plain.sh lb4c ovl-lb4c > twin-lb4c.out 2>&1; echo "$(date '+%F %T') lb4c: $(tail -1 twin-lb4c.out)" >> part2c/run.log
bash twin-plain.sh lb5c ovl-lb5c > twin-lb5c.out 2>&1; echo "$(date '+%F %T') lb5c: $(tail -1 twin-lb5c.out)" >> part2c/run.log
python3 lineb-cases.v7.py read twin-lb4c/boot.log lb2b/abrc-malloc --json part2c/lb4c.json > part2c/lb4c.txt 2>&1; echo "lb4c read rc=$?" >> part2c/run.log
python3 lineb-cases.v7.py read twin-lb5c/boot.log lb2/mr-malloc lb2/mr-pools lb2b/plc-malloc lb2b/plc-pools --json part2c/lb5c.json > part2c/lb5c.txt 2>&1; echo "lb5c read rc=$?" >> part2c/run.log
touch part2c/AB-DONE
}
main "$@"; exit
