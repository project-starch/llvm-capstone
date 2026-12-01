#!/usr/bin/env python3
"""warmup-compare.py CAPTURE (nested lane, 2026-12-02): Amendment 4's warm-up output check.
Per stage, the warm-up's graded lines (@@T3W-ORACLE for SQLite; @@T3W-CHECK and @@T3W-OUT for PostgreSQL) against
u1's (@@B5-*), after t3-read-board.py's own splice cut (clean()). T3DIR (default: this script's directory) must hold
t3-read-board.py. Exit 0 when both stages are EQUAL and non-empty, 1 otherwise."""
import os, re, sys
T = os.path.join(os.environ.get('T3DIR', os.path.dirname(os.path.abspath(__file__))), 't3-read-board.py')
src = open(T).read(); ns = {'__name__': 'x', 'sys': sys, 're': re}
exec(compile(src[src.index('FOREIGN'):src.index('def graded')], T, 'exec'), ns)
log = ns['clean'](open(sys.argv[1], 'rb').read().decode(errors='replace').replace('\r', ''))
cut = lambda a, b: log[log.index('@@QSTEP-BEGIN ' + a):log.index('@@QSTEP-BEGIN ' + b)]
bad = 0
for st, seg, kinds in (('t3-sqlite', cut('T1-sqlite', 'T2-postgres'), ('ORACLE',)),
                       ('t3-postgres', cut('T2-postgres', 'ZZ-'), ('CHECK', 'OUT'))):
    k = '|'.join(kinds)
    w = [re.sub(r'^@@T3W-(\w+) w0 ', r'\1 ', l) for l in seg.split('\n') if re.match(r'@@T3W-(%s) w0 ' % k, l)]
    u = [re.sub(r'^@@B5-(\w+) u1 ', r'\1 ', l) for l in seg.split('\n') if re.match(r'@@B5-(%s) u1 ' % k, l)]
    ok = bool(w) and w == u; bad |= not ok
    print(f'WARMUP {st} w0 {len(w)} graded lines, u1 {len(u)}: {"EQUAL" if ok else "DIFFER"}')
    for l in sorted(set(w) ^ set(u))[:6]:
        print('  ', l[:150])
sys.exit(1 if bad else 0)
