#!/usr/bin/env python3
"""make-ctrgate2-controls.py UART OUTDIR: ctrgate2.py's controls, built from a real capture (boot 01's uart).
Each copy changes only the rows named. real, linear and edge-under must PASS; every other copy must FAIL, each for
its own reason (ctrgate2 prints which bracket or run failed and why)."""
import os, re, sys
src, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
t = open(src, 'rb').read().decode(errors='replace').replace('\r', '')
R = re.compile(r'CTR n=(\d+) instret (\d+) \(2n=(\d+), excess (-?\d+)\) cycles (\d+)(?=\s*$|\s*\n)', re.M)


def write(name, text):
    open(os.path.join(OUT, name), 'w').write(text)


def mut(f, name, only=None):
    cnt = [0]

    def rep(m):
        n, i, c = int(m[1]), int(m[2]), int(m[5]); k = cnt[0]; cnt[0] += 1
        if only is not None and k != only: return m[0]
        i2, c2 = f(n, i, c)
        return f'CTR n={n} instret {i2} (2n={2 * n}, excess {i2 - 2 * n}) cycles {c2}'
    write(name, R.sub(rep, t)); print(name, cnt[0], 'complete rows')


write('real.txt', t)
mut(lambda n, i, c: (2 * n + round(0.01267 * c), c), 'linear.txt')                 # boot 01's fitted slope, every row
mut(lambda n, i, c: (2 * n + int(0.0249 * c), c), 'edge-under.txt', only=3)          # one bracket at rate 0.0249
mut(lambda n, i, c: (2 * n + int(0.02501 * c) + 1, c), 'edge-over.txt', only=3)      # the same bracket just above 0.025
mut(lambda n, i, c: (i + 100000, c), 'corrupt1.txt', only=9)                        # one bracket +100,000 (plain 1, 4M)
mut(lambda n, i, c: (0, c), 'zero-instret.txt')                                     # a silent instret
mut(lambda n, i, c: (i, 0), 'zero-cycles.txt')                                      # a silent cycle counter
mut(lambda n, i, c: (c, c), 'alias.txt')                                            # instret reads the cycle counter
mut(lambda n, i, c: (n + (i - 2 * n), c), 'undercount.txt', only=0)                 # one bracket counts 1 per iteration
write('notrap.txt', t.replace('@@CTRPROBE-END ctrprobe2.plain 1 rc=132', 'NO TRAP\n@@CTRPROBE-END ctrprobe2.plain 1 rc=0', 1))
lines, seen = [], 0
for l in t.split('\n'):  # the 2M row of both repeats of the first run: no repeat has 1M, 2M and 4M complete
    if l.startswith('CTR n=2000000') and seen < 2: seen += 1; continue
    lines.append(l)
write('missing2m.txt', '\n'.join(lines))
write('empty.txt', 'nothing here\n')
