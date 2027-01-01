#!/usr/bin/env python3
"""grade.py BOOTLOG (compiler lane, 2027-01-02): the straddle reproducer stage's twin grade. PASS needs: the stage ran to
@@STRAD-STAGE-END and @@QSTEP-END rc=0; broken: every run rc 3 with 2 unit fails each (the check fires); every other mode:
every run rc 0, no unit fail, no other rc. Exit 0 PASS, 1 FAIL, 2 no data."""
import re, sys
t = open(sys.argv[1], 'rb').read().decode('latin1').replace('\r', '')
T = {m.group(1): dict(kv.split('=') for kv in m.group(2).split()) for m in re.finditer(r'^@@STRAD-TOTAL (\w+) (.*)$', t, re.M)}
if not T: print('NO DATA: no @@STRAD-TOTAL lines'); sys.exit(2)
bad = []
if '@@STRAD-STAGE-END' not in t: bad.append('no STAGE-END')
if not re.search(r'^@@QSTEP-END \S+STRAD\S* rc=0', t, re.M): bad.append('QSTEP-END not rc=0')
for m, d in T.items():
    d = {k: int(v) for k, v in d.items()}
    ok = (d['rc3'] == d['runs'] and d['unit_fails'] == 2 * d['runs']) if m == 'broken' else (d['rc0'] == d['runs'] and d['unit_fails'] == 0)
    print(('PASS ' if ok else 'FAIL ') + m + ' ' + ' '.join(f'{k}={v}' for k, v in d.items()))
    if not ok: bad.append(m)
for need in ('broken', 'atouch', 'sib', 'plain', 'cold', 'warm'):
    if need not in T: bad.append('missing ' + need)
print('GRADE', 'PASS' if not bad else 'FAIL ' + ', '.join(bad)); sys.exit(1 if bad else 0)
