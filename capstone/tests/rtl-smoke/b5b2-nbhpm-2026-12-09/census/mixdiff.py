#!/usr/bin/env python3
"""mixdiff.py BENCH...: per benchmark, Full's executed instructions in its .dom window against Plain's in its native
window (minus the helper Full ran in its low window, which Plain's low window also holds: imagick's imagevalidate),
by group. Groups are by encoding; under CRVC a compressed encoding may be a capability op in Full, so compressed
classes are reported apart. Exits 1 if a run's mix.txt or its QSTEP rc=0 is missing (no data is never a zero)."""
import re, sys, os
K = os.path.dirname(os.path.abspath(__file__))
W = {0x03: 'load', 0x07: 'fp-load', 0x0b: 'custom-0', 0x0f: 'fence', 0x13: 'alu-imm', 0x17: 'auipc', 0x1b: 'alu-imm', 0x23: 'store',
     0x27: 'fp-store', 0x2b: 'cap (custom-1)', 0x2f: 'amo', 0x33: 'alu', 0x37: 'lui', 0x3b: 'alu', 0x43: 'fp', 0x47: 'fp', 0x4b: 'fp',
     0x4f: 'fp', 0x53: 'fp', 0x5b: 'cap (0x5B)', 0x63: 'branch', 0x67: 'jalr', 0x6f: 'jal', 0x73: 'system', 0x7b: 'custom-3'}
C = {(0, 0): 'c.alu', (0, 1): 'c.fp-load', (0, 2): 'c.load', (0, 3): 'c.load', (0, 5): 'c.fp-store', (0, 6): 'c.store', (0, 7): 'c.store',
     (1, 0): 'c.alu', (1, 1): 'c.alu', (1, 2): 'c.alu', (1, 3): 'c.alu', (1, 4): 'c.alu', (1, 5): 'c.jump', (1, 6): 'c.branch', (1, 7): 'c.branch',
     (2, 0): 'c.alu', (2, 1): 'c.fp-load', (2, 2): 'c.load', (2, 3): 'c.load', (2, 4): 'c.mv/jr/add', (2, 5): 'c.fp-store', (2, 6): 'c.store', (2, 7): 'c.store'}
def read(path, two=False):
    t = open(path).read()
    g = {}
    pre = ('W2', 'C2') if two else ('W', 'C')
    for op, f3, n in re.findall(rf'^{pre[0]} op=0x([0-9a-f]+) f3=(\d) (\d+)$', t, re.M):
        k = W.get(int(op, 16), f'op 0x{op}'); g[k] = g.get(k, 0) + int(n)
    for q, f3, n in re.findall(rf'^{pre[1]} q=(\d) f3=(\d) (\d+)$', t, re.M):
        k = C[(int(q), int(f3))]; g[k] = g.get(k, 0) + int(n)
    tot = int(re.search(r'^IN2 (\d+)$' if two else r'^IN (\d+)$', t, re.M).group(1))
    assert sum(g.values()) == tot, (path, sum(g.values()), tot)
    return tot, g
bad = 0
for b in sys.argv[1:]:
    fd, pd = [os.path.join(K, f'run-{a}-{p}{b}') for a, p in (('F', 'B5TL1-'), ('P', 'PLM-'))]
    ok = all(os.path.exists(d + '/mix.txt') and re.search(r'@@QSTEP-END \S+ rc=0', open(d + '/console.log', errors='replace').read()) for d in (fd, pd))
    if not ok: print(b, 'NO DATA'); bad = 1; continue
    ft, fg = read(fd + '/mix.txt'); ht, hg = read(fd + '/mix.txt', two=True); pt, pg = read(pd + '/mix.txt')
    pt -= ht
    for k, v in hg.items(): pg[k] = pg.get(k, 0) - v
    print(f'{b}: Full {ft:,} Plain {pt:,} (helper {ht:,} removed) ratio {ft / pt:.4f}; delta by group, % of Plain:')
    keys = sorted(set(fg) | set(pg), key=lambda k: -abs(fg.get(k, 0) - pg.get(k, 0)))
    for k in keys:
        d = fg.get(k, 0) - pg.get(k, 0)
        if abs(d) / pt >= 0.002: print(f'   {k:16s} F {fg.get(k, 0):>14,} P {pg.get(k, 0):>14,} delta {100 * d / pt:+6.2f} %')
sys.exit(bad)
