#!/bin/bash
# grade-lineb-controls.sh OUTDIR (nested lane, 2026-12-01): grade-lineb.py's controls on recorded twin captures.
# Each control prints its grade and the expected one. Refuses an existing OUTDIR.
main() {
cd <hdd>/capstone/nested/b5b2/corpus || exit 1
local O=${1:?outdir}; [ ! -e "$O" ] || { echo "STOP $O exists"; return 2; }; mkdir -p "$O"
echo "# grade-lineb.py $(sha256sum grade-lineb.py | cut -c1-16), splice-corpus.py $(sha256sum splice-corpus.py | cut -c1-16), lineb-cases.v8.py $(sha256sum lineb-cases.v8.py | cut -c1-16); $(date '+%F %T') +08"
python3 grade-lineb.py emit twin-lb1/boot.log $O/lb1.json lineb-cases.v8.py read LOG lb/memcached-plain lb/ffmpeg-plain lb/wireshark-plain lb/wmem-malloc lb/wmem-pools > $O/emit-lb1.txt 2>&1 || { echo "STOP emit lb1"; return 2; }
python3 grade-lineb.py emit twin-pgmm1/boot.log $O/pg.json read-pgmm.py LOG > $O/emit-pg.txt 2>&1 || { echo "STOP emit pg"; return 2; }
python3 splice-corpus.py twin-lb1/boot.log $O/lb1-spliced.log > $O/splice-lb1.txt
python3 splice-corpus.py twin-pgmm1/boot.log $O/pg-spliced.log > $O/splice-pg.txt
local n; n=$(grep -a -n -m1 '@@CASE-BEGIN wmem-pools ' twin-lb1/boot.log | cut -d: -f1); head -n $((n+40)) twin-lb1/boot.log > $O/lb1-cut.log
python3 - "$O" <<'PY'
import sys
O = sys.argv[1]
t = open('twin-lb1/boot.log', errors='replace').read()
c = '00_3c8be14c82_rpcrdma_write_offsets_global-buggy'
i = t.index(f'@@CASE-BEGIN wmem-pools {c}\n'); j = t.index(f'@@CASE-END wmem-pools {c}', i)
seg = '\n'.join(l for l in t[i:j].split('\n') if 'fault' not in l and 'CAPSTONE' not in l)
open(f'{O}/lb1-nofault.log', 'w').write(t[:i] + seg + t[j:])
PY
local name log pred want rc
while read -r name log pred want; do
  python3 grade-lineb.py grade $log $O/$pred $O/g-$name > $O/g-$name.txt 2>&1; rc=$?
  echo "$name: grade $rc (expected $want) $([ $rc = $want ] && echo PASS || echo FAIL) | $(grep -a -E '^CELLS' $O/g-$name.txt) $(grep -a -m1 -E '^DIFF' $O/g-$name.txt | cut -c1-160)"
done <<LIST
lb1-self twin-lb1/boot.log lb1.json 0
lb1-spliced $O/lb1-spliced.log lb1.json 0
lb1-cut $O/lb1-cut.log lb1.json 2
lb1-nofault $O/lb1-nofault.log lb1.json 1
pg-self twin-pgmm1/boot.log pg.json 0
pg-spliced $O/pg-spliced.log pg.json 0
pg-vs-lb1 twin-lb1/boot.log pg.json 2
LIST
echo "spliced lines: lb1 $(cat $O/splice-lb1.txt), pg $(cat $O/splice-pg.txt)"
}
main "$@"; exit
