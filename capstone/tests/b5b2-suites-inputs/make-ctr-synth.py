#!/usr/bin/env python3
"""make-ctr-synth.py SRC_CAPTURE OUTDIR: the two synthetic reader tests of ctrgate.py (b5b2-suites Amendment 1).
A copy of a real ctrprobe2 capture with each repeat's n=4M instret replaced; cycles and every other line unchanged, so
each tolerance still comes from the real cycle counts:
  ctr-synth-pass.log: d(4M) = d(1M) + 6,000,000 + 2 x 421       (ctrgate must PASS)
  ctr-synth-fail.log: d(4M) = d(1M) + 6,000,000 + tolerance + 1 (ctrgate must FAIL)"""
import re, sys, math
src, S = sys.argv[1], sys.argv[2]
t = open(src, 'rb').read().decode(errors='replace').replace('\r', '')
pat = re.compile(r'CTR n=(\d+) instret (\d+) \(2n=(\d+), excess (-?\d+)\) cycles (\d+)')
def make(mode):
    lines = t.split('\n'); rows = [i for i, l in enumerate(lines) if pat.search(l)]
    for k in range(0, len(rows), 4):
        m = {int(pat.search(lines[i])[1]): (i, pat.search(lines[i])) for i in rows[k:k + 4]}
        (i1, m1), (i4, m4) = m[1000000], m[4000000]
        tol = 421 * sum(math.ceil(int(x[5]) / 250000) + 1 for x in (m1, m4))
        d4 = int(m1[2]) + 6000000 + (2 * 421 if mode == 'pass' else tol + 1)
        lines[i4] = pat.sub(f'CTR n=4000000 instret {d4} (2n=8000000, excess {d4 - 8000000}) cycles {m4[5]}', lines[i4])
    open(f'{S}/ctr-synth-{mode}.log', 'w').write(
        '# SYNTHETIC: a copy of c4/kernels/ktest/CTR2-icount0.log (ctrprobe2 on the twin under -icount shift=0) with each repeat\'s n=4M instret set to '
        + ('d(1M) + 6,000,000 + 2 x 421' if mode == 'pass' else 'd(1M) + 6,000,000 + tolerance + 1')
        + '; cycles and every other line unchanged. A reader test, not a measurement.\n' + '\n'.join(lines))
make('pass'); make('fail')
