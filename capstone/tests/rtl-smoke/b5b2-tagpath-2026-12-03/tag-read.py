#!/usr/bin/env python3
"""tag-read.py UART...: the b5b2-tagpath reading (runtime lane, 2026-12-03). Per capture and stage:
 - the stage bracket (@@HPM stage0-<n> .. stage1-<n>): deltas of cycle, instret and the six events the HPMFW line names;
 - the stage-INTERNAL windows: consecutive '@@HPM hb-<uptime>' snapshots (TRAPTEST-prefixed or not) whose uptimes both lie
   inside one command window [up0, up1] of that stage (@@SPEC-END lines after the stage's @@QSTEP-BEGIN); summed per stage;
 - the 280 s sleep background (sleep0..sleep1).
Prints per stage: cycles, instret, IPC, each event per k instructions and (ev28) per cycle, for the bracket and the internal
windows. With --fit STAGE: least squares of window cycles on (instret, ev26, ev2) over that stage's internal windows.
Exits 1 if a capture lacks the HPMFW line or a stage lacks its bracket."""
import re, sys
args = sys.argv[1:]; fit = None
if '--fit' in args:
    i = args.index('--fit'); fit = args[i + 1]; del args[i:i + 2]
bad = 0
for p in args:
    t = open(p, errors='replace').read()
    fw = re.search(r'HPMFW ev=(\S+) inh=\S+ scen=\S+ trap=(\d+)', t)
    if not fw:
        print('NO HPMFW', p); bad = 1; continue
    names = ['cycle', 'instret'] + ['ev' + e for e in fw.group(1).split(',')]
    snaps = {m.group(1): [int(x) for x in m.group(2).split()] for m in re.finditer(r'@@HPM (\S+)((?: \d+){8})', t)}
    hb = sorted((float(k[3:]), v) for k, v in snaps.items() if k.startswith('hb-'))
    # command windows per stage
    win = {}; cur = None
    for l in t.splitlines():
        m = re.search(r'@@QSTEP-BEGIN (\S+)', l)
        if m: cur = m.group(1); win[cur] = []; continue
        m = re.search(r'@@SPEC-END \S+ run \S+ \S+ rc=0 up0=([\d.]+) up1=([\d.]+)', l)
        if m and cur: win[cur].append((float(m.group(1)), float(m.group(2))))
    D = lambda a, b: [(y - x) % (1 << 64) for x, y in zip(a, b)]
    print(p.split('/')[-2], 'HPMFW ev=%s trap=%s' % (fw.group(1), fw.group(2)))
    if 'sleep0' in snaps and 'sleep1' in snaps:
        s = D(snaps['sleep0'], snaps['sleep1']); print('  sleep   ' + ' '.join('%s=%d' % (n, x) for n, x in zip(names, s)))
    for st in win:
        a, b = snaps.get('stage0-' + st), snaps.get('stage1-' + st)
        if not (a and b):
            print('  NO BRACKET', st); bad = 1; continue
        d = D(a, b)
        line = lambda d, tag: '  %-28s %-8s cyc %.4gG ins %.4gG ipc %.4f ' % (st[:28], tag, d[0] / 1e9, d[1] / 1e9, d[1] / d[0]) + ' '.join(
            ('%s %.3f/ki' % (n, 1000.0 * x / d[1])) + (' (%.2f%% cyc)' % (100.0 * x / d[0]) if n == 'ev28' else '') for n, x in zip(names[2:], d[2:]))
        print(line(d, 'bracket'))
        ws = [(ua, va, ub, vb) for (ua, va), (ub, vb) in zip(hb, hb[1:]) if any(u0 <= ua and ub <= u1 for u0, u1 in win[st])]
        if ws:
            tot = [sum(x) for x in zip(*[D(va, vb) for _, va, _, vb in ws])]
            print(line(tot, 'in(%d)' % len(ws)))
        if fit and st.endswith(fit) and len(ws) >= 4:
            import numpy as np
            rows = [D(va, vb) for _, va, _, vb in ws]
            y = np.array([r[0] for r in rows], float)
            X = np.array([[r[1], r[names.index('ev26')], r[names.index('ev2')], 1.0] for r in rows], float)
            c, *_ = np.linalg.lstsq(X, y, rcond=None)
            print('  FIT %s over %d windows: cycles = %.3f*instret + %.1f*ev26 + %.1f*ev2 + %.3g  (correlational)' % (st, len(ws), *c))
sys.exit(bad)
