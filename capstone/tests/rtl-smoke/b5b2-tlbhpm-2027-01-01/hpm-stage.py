#!/usr/bin/env python3
"""hpm-stage.py UART [UART...]: per-stage HPM deltas of an nbhpm capture (runtime lane, 2026-12-09). Reads the firmware's
'HPMFW ev=a,b,c,d,e,f ...' line and the '@@HPM <label> cycle instret h3..h8' lines /hpmread prints: idle0/idle1 around a
30 s sleep, stage0-<n>/stage1-<n> around each stage's run.sh. Per window prints cycles, instret, IPC and each event as a
count, per 1,000 instructions and per 1,000 cycles. Exits 1 (NO DATA) when a capture has no HPMFW line, no idle pair, a
stage0 without its stage1, or no stage at all; never prints a zero for an absent reading."""
import re, sys
bad = 0
for p in sys.argv[1:]:
    t = open(p, errors='replace').read()
    fw = re.search(r'HPMFW ev=([\d,]+) inh=(\S+) scen=(\S+) trap=(\d+)', t)
    snaps = {}
    for lab, vals in re.findall(r'@@HPM (\S+)((?: \d+){8})', t):
        snaps.setdefault(lab, [int(x) for x in vals.split()])
    stages = [m for m in re.findall(r'@@HPM stage0-(\S+)', t)]
    if not fw or 'idle0' not in snaps or 'idle1' not in snaps or not stages:
        print('NO DATA', p, 'fw' if not fw else '', 'idle' if 'idle0' not in snaps else '', 'stages' if not stages else ''); bad = 1; continue
    names = ['ev' + e for e in fw.group(1).split(',')]
    print(f'{p}: HPMFW ev={fw.group(1)} inh={fw.group(2)} scen={fw.group(3)} trap={fw.group(4)}')
    for lab, a, b in [('idle', 'idle0', 'idle1')] + [(s, 'stage0-' + s, 'stage1-' + s) for s in stages]:
        if b not in snaps:
            print('  NO DATA', lab, 'has no', b); bad = 1; continue
        d = [(y - x) % (1 << 64) for x, y in zip(snaps[a], snaps[b])]
        cyc, ins = d[0], d[1]
        evs = ' '.join(f'{n}={x} ({1000.0 * x / ins:.3f}/ki, {1000.0 * x / cyc:.3f}/kc)' for n, x in zip(names, d[2:]))
        print(f'  {lab}: cycles={cyc} instret={ins} ipc={ins / cyc:.4f} {evs}')
sys.exit(bad)
