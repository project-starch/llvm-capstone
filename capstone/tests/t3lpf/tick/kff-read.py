#!/usr/bin/env python3
"""kff-read.py A1 A2 B1 B2 (nested lane, 2026-12-27): Amendment 4's reading of the four kff captures (uart.txt), two of
CF-SC-LPF-kffA (stock first) and two of -kffB (heads first). Per boot: every command's seconds from its @@SPEC-END
up0/up1, and heads against stock for makerand, test.pl and the stage (run0 + run1). Then each order's mean, Delta =
kffA mean - kffB mean, the mean of the two orders, and R = kffA mean - 4.691. A capture without both stages, both
commands, rc 0 on each, or with its stages in an order other than its image's, exits 2. Outputs and gates are graded by
grade-spec-chain-v2.py + results-ft.py + ft-read-gate.py, not here."""
import re, sys
if len(sys.argv) != 5:
    sys.exit(__doc__)
want = {0: ['stock', 'heads'], 1: ['stock', 'heads'], 2: ['heads', 'stock'], 3: ['heads', 'stock']}
res = []
for k, path in enumerate(sys.argv[1:]):
    t = open(path, 'rb').read().decode(errors='replace').replace('\r', '')
    st, cur, order = {}, None, []
    for ln in t.split('\n'):
        m = re.search(r'TRAPTEST: stage (B5TL1P?)-500\.perlbench_r bound', ln)
        if m:
            cur = 'heads' if m.group(1) == 'B5TL1P' else 'stock'; order.append(cur); st[cur] = {}; continue
        m = re.search(r'@@SPEC-END (\d) run \S+ (\d) rc=(\d+) up0=([0-9.]+) up1=([0-9.]+)', ln)
        if m and cur:
            st[cur][int(m.group(1))] = (int(m.group(3)), float(m.group(4)), float(m.group(5)))
    if order != want[k] or any(sorted(st[a]) != [0, 1] or any(v[0] for v in st[a].values()) for a in st):
        print(f'ERROR {path}: stages {order}, expected {want[k]}, each with commands 0 and 1 at rc 0'); sys.exit(2)
    run = lambda a, i: st[a][i][2] - st[a][i][1]
    u, p = run('stock', 0) + run('stock', 1), run('heads', 0) + run('heads', 1)
    r = dict(stage=100 * (p / u - 1), mk=100 * (run('heads', 0) / run('stock', 0) - 1),
             tp=100 * (run('heads', 1) / run('stock', 1) - 1))
    res.append(r)
    print(f"BOOT {'kffA' if k < 2 else 'kffB'} {path}: " + '; '.join(
        f"{a} {['makerand', 'test.pl'][i]} {run(a, i):.2f} s [{st[a][i][1]:.2f}, {st[a][i][2]:.2f}]" for a in order for i in (0, 1)))
    print(f"  stage {r['stage']:+.3f} % makerand {r['mk']:+.3f} % test.pl {r['tp']:+.3f} %")
for q, lab in (('stage', 'stage'), ('mk', 'makerand'), ('tp', 'test.pl')):
    A, B = (res[0][q] + res[1][q]) / 2, (res[2][q] + res[3][q]) / 2
    print(f"ORDER {lab}: kffA mean {A:+.3f} % (span {abs(res[0][q] - res[1][q]):.3f}), kffB mean {B:+.3f} % "
          f"(span {abs(res[2][q] - res[3][q]):.3f}), Delta {A - B:+.3f}, mean of the orders {(A + B) / 2:+.3f} %"
          + (f", R {A - 4.691:+.3f}" if q == 'stage' else ''))
