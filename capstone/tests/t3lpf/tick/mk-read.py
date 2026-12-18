#!/usr/bin/env python3
"""mk-read.py CAPTURE (nested lane, 2026-12-19): the reader of P2 (PREREG-board-pl.md Amendment 2), one boot of
CF-SC-LPF-ftmkA or -ftmkB: two SPEC run.sh stages of 500.perlbench_r cut to makerand. Per stage, inside its
'@@QSTEP-BEGIN <stage>' .. '@@QSTEP-END <stage> rc=N' span: QSTEP rc, command 0's '@@SPEC-END 0 run capstone-lifetimes 0
rc=R up0=A up1=B' (seconds = B - A), and makerand.out decoded from its in-band '@@SPEC-FILE capstone-lifetimes
makerand.out' block (gzip+base64; inside it every '[ <t>] ...' and 'TRAPTEST: ...' line is removed, as
grade-spec-chain-v2.py's INBAND does). Prints STAGE lines, then PAIR heads/stock - 1 and which arm ran first.
Exit 0: the control line 'TRAPTEST: control smoke.dom rc=7' is present, exactly two stages (B5TL1-500.perlbench_r = stock,
B5TL1P-500.perlbench_r = heads) each QSTEP rc=0, command 0 rc=0, and makerand.out sha256 = SPEC's 539d02dc...;
exit 1 otherwise (a reading is printed where one exists); exit 2 when no stage is found. Extra args are ignored."""
import base64, gzip, hashlib, re, sys
REF = '539d02dc10fabf7096fdc8331ec144d1e42f813913ec48e4f611bce3f840950e'
ARMS = {'B5TL1-500.perlbench_r': 'stock', 'B5TL1P-500.perlbench_r': 'heads'}
IB = re.compile(r'(?:\[ *\d+\.\d+\] |TRAPTEST: )[^\n]*\n')
log = open(sys.argv[1], 'rb').read().decode(errors='replace').replace('\r', '')
bad = []
if 'TRAPTEST: control smoke.dom rc=7' not in log:
    bad.append('C: no control line')
spans = list(re.finditer(r'@@QSTEP-BEGIN (\S+)\n(.*?)@@QSTEP-END \1 rc=(\d+)', log, re.S))
if not spans:
    print('ERROR: no QSTEP span'); sys.exit(2)
got = {}
for m in spans:
    st, body, qrc = m.group(1), m.group(2), int(m.group(3))
    arm = ARMS.get(st)
    if arm is None:
        bad.append(f'unknown stage {st}'); continue
    e = re.search(r'@@SPEC-END 0 run capstone-lifetimes 0 rc=(\d+) up0=([0-9.]+) up1=([0-9.]+)', body)
    f = re.search(r'@@SPEC-FILE capstone-lifetimes makerand\.out\n(.*?)@@SPEC-FILE-END', body, re.S)
    sha = None
    if f:
        b64 = IB.sub('', f.group(1))
        try:
            sha = hashlib.sha256(gzip.decompress(base64.b64decode(''.join(b64.split()), validate=True))).hexdigest()
        except Exception as x:
            bad.append(f'{st}: makerand.out unreadable ({type(x).__name__})')
    if not e:
        bad.append(f'{st}: no command 0 end'); print(f'STAGE {st} ({arm}) QSTEP rc={qrc}: no command 0 end'); continue
    rc, s = int(e.group(1)), float(e.group(3)) - float(e.group(2))
    got[arm] = (s, m.start())
    ok = qrc == 0 and rc == 0 and sha == REF
    print(f'STAGE {st} ({arm}) QSTEP rc={qrc} makerand rc={rc} run {s:.2f} s makerand.out {sha and sha[:16]} '
          f'{"= SPEC" if sha == REF else "DIFFERS"}')
    if not ok:
        bad.append(f'{st}: qstep {qrc}, rc {rc}, output {"ok" if sha == REF else "not SPEC"}')
if sorted(got) != ['heads', 'stock'] or len(spans) != 2:
    bad.append(f'stages read: {sorted(got)} of {len(spans)} spans')
if 'heads' in got and 'stock' in got:
    first = min(got, key=lambda a: got[a][1])
    print(f'PAIR makerand run time: stock {got["stock"][0]:.2f} heads {got["heads"][0]:.2f} change '
          f'{100 * (got["heads"][0] / got["stock"][0] - 1):+.3f} % (first in boot: {first})')
if bad:
    print('GRADE BAD: ' + ' | '.join(bad)); sys.exit(1)
print('GRADE OK'); sys.exit(0)
