#!/usr/bin/env python3
"""hb-split.py UART...: the heartbeat split of the HPM probe. Each '@@HPM hb-<uptime> cycle instret h3..h8' line is a
snapshot taken by /init's 120 s heartbeat. A window between two consecutive heartbeat snapshots is PERL if both lie
inside perl's [up0, up1] (from @@SPEC-END), HASH if both lie inside [up1, the stage1 uptime from @@IRQ], else mixed
(not read). Per read window: rates per second of uptime and per thousand instructions, for each event the HPMFW line
names. Exits 1 if a capture has no PERL window or no HASH window, or no HPMFW line."""
import re, sys
bad = 0
for p in sys.argv[1:]:
    t = open(p, errors='replace').read()
    fw = re.search(r'HPMFW ev=(\S+) ', t)
    m = re.search(r'@@SPEC-END \S+ run \S+ \S+ rc=0 up0=([\d.]+) up1=([\d.]+)', t)
    s1 = re.search(r'@@IRQ stage1-\S+ up=([\d.]+)', t)
    hb = [(float(a), [int(x) for x in b.split()]) for a, b in re.findall(r'@@HPM hb-([\d.]+)((?: \d+){8})', t)]
    if not (fw and m and s1 and len(hb) >= 2):
        print('NO DATA', p); bad = 1; continue
    names = ['cycle', 'instret'] + ['ev' + e for e in fw.group(1).split(',')]
    up0, up1, st1 = float(m.group(1)), float(m.group(2)), float(s1.group(1))
    print(p.split('/')[-2], 'perl [%.1f, %.1f] hash [%.1f, %.1f] heartbeats %d' % (up0, up1, up1, st1, len(hb)))
    got = set()
    for (ua, va), (ub, vb) in zip(hb, hb[1:]):
        kind = 'PERL' if up0 <= ua and ub <= up1 else 'HASH' if up1 <= ua and ub <= st1 else None
        if not kind:
            continue
        got.add(kind)
        d = [(y - x) % (1 << 64) for x, y in zip(va, vb)]
        dt = ub - ua
        print('  %-4s %.1f..%.1f (%.1f s) ' % (kind, ua, ub, dt) +
              ' '.join('%s %.1f/s %.3f/ki' % (n, x / dt, 1000.0 * x / d[1]) for n, x in zip(names[2:], d[2:])) +
              ' ipc %.4f' % (d[1] / d[0]))
    if got != {'PERL', 'HASH'}:
        print('  MISSING', {'PERL', 'HASH'} - got); bad = 1
sys.exit(bad)
