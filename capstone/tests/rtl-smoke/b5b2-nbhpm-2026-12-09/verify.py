#!/usr/bin/env python3
"""verify.py: every nbhpm image's overlay equals its campaign image's except ./init (changed) and ./hpmread (added); the
firmware tree differs from sbi-keep 25b14da6 only in lib/sbi/sbi_init.c; prints each image's sha256 and size. Exit 1 on any
other difference or a missing image."""
import os, subprocess, sys, hashlib
H = os.environ['CAPSTONE_HDD']; K = H + '/nbhpm'
SRC = {'F': H + '/c4/agpkit/CF-AGP-{g}', 'S': H + '/c4/agpkit/CS-AGP-{g}', 'P': H + '/plaincamp/img/PLM-{g}'}
rd = lambda p: dict((l.split()[1], l.split()[0]) for l in open(p) if l.strip())
bad = 0
for a in 'FSP':
    d = subprocess.run(['git', '-C', f'{K}/sbi-hpm{a}', 'diff', '--name-only', '25b14da6'], capture_output=True, text=True).stdout.split()
    if d != ['lib/sbi/sbi_init.c']: print('FW', a, 'diff', d); bad = 1
    for g in ('g4mk', 'g2i', 'gtr', 'g1b'):
        src = (H + '/gtr/img/PLM') if (a, g) == ('P', 'gtr') else SRC[a].format(g=g)
        o = f'{K}/HPM{a}-{g}'
        if not os.path.exists(o + '/fw_payload.bin'): print('MISSING', o); bad = 1; continue
        x, y = rd(src + '/overlay-files.sha256'), rd(o + '/overlay-files.sha256')
        diff = sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))
        ok = diff == ['./hpmread', './init'] and './hpmread' not in x
        if not ok: bad = 1
        h = hashlib.sha256(open(o + '/fw_payload.bin', 'rb').read()).hexdigest()
        print(f'HPM{a}-{g} {h} {os.path.getsize(o + "/fw_payload.bin")} overlay-diff={diff} {"OK" if ok else "BAD"} src={src}')
sys.exit(bad)
