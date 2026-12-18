#!/usr/bin/env python3
"""Build the SPEC-train-on-Optimized table from the binding grade files.
Stage time = sum of every runN: line. A grade file without a PASS verdict line is NO READING and
is reported as such (never as a number). Exits 2 if any expected row is missing.
Amendment 6: the Plain x264 cell is the TP-a5 capture regraded by crng-a6-check.sh (strip-crng.py, then the unchanged
binding grader), as committed in crng-a6/; both binding NO READINGs stay on record and are printed."""
import glob, math, os, re, sys
R = os.environ['CAPSTONE_HDD'] + '/vkc/run/'
ARM = {'F': 'CF', 'S': 'CS', 'P': 'PLM'}
STAGES = [('lbm', '519.lbm_r-train-native'), ('imagick', '538.imagick_r-train-native'),
          ('nab', '544.nab_r-train-native'), ('perlbench', '500.perlbench_r-train-native'),
          ('x264', '525.x264_r-train-native'), ('mcf (reduced)', '505.mcf_r-train-native-red'),
          ('xz c0 (reduced)', '557.xz_r-train-c0-native-red'), ('xz c1', '557.xz_r-train-c1-native-ir')]

A6 = {('P', '525.x264_r-train-native'): os.path.join(os.path.dirname(os.path.abspath(__file__)), 'crng-a6/TP-a5-20261218-x264.grade.txt')}

def read(arm, stem):
    fs = sorted(glob.glob(f'{R}b?-T{arm}-*-{ARM[arm]}-{stem}.grade.txt'))
    if (arm, stem) in A6:
        for f in fs: print(f'binding (kept on record): {f.split("/")[-1]}: '
                           + ('NO READING' if 'NO READING done=yes' in open(f).read() else 'see file'), file=sys.stderr)
        fs = [A6[(arm, stem)]]
    out = []
    for f in fs:
        t = open(f, errors='replace').read()
        ok = re.search(r'^B5B2-SPECCHAIN C=ok \S+=PASS done=yes$', t, re.M)
        runs = [float(x) for x in re.findall(r'^\s*run\d+: rc 0 ([0-9.]+) s', t, re.M)]
        out.append((f.split('/')[-1], (sum(runs) if ok and runs else None), len(runs)))
    return out

missing = 0
val = {}
print('| stage | Plain s | +Spatial s | Full s | F/P | S/P | F/S |')
print('|---|---|---|---|---|---|---|')
for name, stem in STAGES:
    row = {}
    for a in 'PSF':
        rs = read(a, stem)
        good = [r for r in rs if r[1] is not None]
        if len(good) > 1: sys.exit(f'two readings for {a} {stem}: {good}')
        row[a] = good[0][1] if good else None
        if not good: missing += 1
    val[name] = row
    f = lambda x: f'{x:,.2f}' if x else 'NO READING'
    q = lambda a, b: f'{row[a]/row[b]:.4f}' if row[a] and row[b] else '-'
    print(f'| {name} | {f(row["P"])} | {f(row["S"])} | {f(row["F"])} | {q("F","P")} | {q("S","P")} | {q("F","S")} |')
xz = {a: (val['xz c0 (reduced)'][a] + val['xz c1'][a]) if val['xz c0 (reduced)'][a] and val['xz c1'][a] else None for a in 'PSF'}
print(f'| xz (c0 reduced) = c0-red + c1 | ' + ' | '.join(f'{xz[a]:,.2f}' if xz[a] else '-' for a in 'PSF')
      + ' | ' + ' | '.join(f'{xz[a]/xz[b]:.4f}' if xz[a] and xz[b] else '-' for a, b in [('F','P'),('S','P'),('F','S')]) + ' |')
rows = ['lbm', 'imagick', 'nab', 'perlbench', 'x264', 'mcf (reduced)']
# gcc train01 is not rerun here: the PREREG's geomean takes it from b5b2-vkc RESULTS.md "Final" (N=3/3/4).
GCC = {('F', 'P'): 1.2836, ('S', 'P'): 1.2714, ('F', 'S'): 1.0096}
print('| gcc train01 (b5b2-vkc final, N=3/3/4) | | | | 1.2836 | 1.2714 | 1.0096 |')
for a, b in [('F', 'P'), ('S', 'P'), ('F', 'S')]:
    rs = [val[r][a] / val[r][b] for r in rows if val[r][a] and val[r][b]]
    if xz[a] and xz[b]: rs.append(xz[a] / xz[b])
    rs.append(GCC[(a, b)])
    print(f'geomean {a}/{b} over {len(rs)} rows: {math.exp(sum(map(math.log, rs))/len(rs)):.4f}' if rs else f'{a}/{b}: none')
if missing:
    print(f'MISSING readings: {missing}', file=sys.stderr); sys.exit(2)
