#!/usr/bin/env python3
"""Amendment 7: the SPEC-train-on-Optimized table at N = 3.
Run 1 of every arm and stage is the N = 1 row (train-table.py's reading, Plain x264 = crng-a6/TP-a5). Runs 2 and 3 are
the Amendment 7 sessions' captures (b?-T?-a7-*), each read after strip-crng.py by the arm's unchanged binding grader
(read-a7.sh writes $CAPSTONE_HDD/vkc/run/crng-a7/<capture>/grade.txt and its row in crng-a7.txt). Stage time = the sum
of the grade's runN: lines; a grade without its PASS verdict is NO READING, never a number. Per arm and stage: the runs,
their mean and spread ((max - min) / mean); ratios are ratios of means. Exits 2 if a stage has fewer than three
readings on any arm (and prints what it has), so a partial table never reads as the final one."""
import glob, math, os, re, sys
H = os.environ['CAPSTONE_HDD']; R = H + '/vkc/run/'; K = os.path.dirname(os.path.abspath(__file__))
ARM = {'F': 'CF', 'S': 'CS', 'P': 'PLM'}
STAGES = [('perlbench', '500.perlbench_r-train-native'), ('lbm', '519.lbm_r-train-native'),
          ('imagick', '538.imagick_r-train-native'), ('nab', '544.nab_r-train-native'),
          ('x264', '525.x264_r-train-native'), ('mcf (reduced)', '505.mcf_r-train-native-red'),
          ('xz c0 (reduced)', '557.xz_r-train-c0-native-red'), ('xz c1', '557.xz_r-train-c1-native-ir')]
A6 = {('P', '525.x264_r-train-native'): K + '/crng-a6/TP-a5-20261218-x264.grade.txt'}

def val(f):
    t = open(f, errors='replace').read()
    ok = re.search(r'^B5B2-SPECCHAIN C=ok \S+=PASS done=yes$', t, re.M)
    runs = [float(x) for x in re.findall(r'^\s*run\d+: rc 0 ([0-9.]+) s', t, re.M)]
    return sum(runs) if ok and runs else None

def readings(arm, stem):
    # run 1: the N = 1 row
    if (arm, stem) in A6: r1 = [A6[(arm, stem)]]
    else: r1 = [f for f in sorted(glob.glob(f'{R}b?-T{arm}-*-{ARM[arm]}-{stem}.grade.txt')) if '-a7-' not in f]
    g1 = [(os.path.basename(f), val(f)) for f in r1 if val(f) is not None]
    if len(g1) != 1: sys.exit(f'{arm} {stem}: expected one N = 1 reading, found {g1}')
    # runs 2, 3: the Amendment 7 captures, read after the strip
    a7 = sorted(glob.glob(f'{R}crng-a7/b?-T{arm}-a7-*-{ARM[arm]}-{stem}/grade.txt'))
    g7 = [(f.split('/')[-2], val(f)) for f in a7]
    return g1 + g7

short = 0; mean = {}
print('| stage | arm | runs (s) | mean (s) | spread |'); print('|---|---|---|---|---|')
for name, stem in STAGES:
    mean[name] = {}
    for a in 'PSF':
        rs = readings(a, stem); good = [v for _, v in rs if v is not None]
        bad = [n for n, v in rs if v is None]
        m = sum(good) / len(good) if good else None; mean[name][a] = m if len(good) == 3 else None
        if len(good) != 3: short += 1
        sp = f'{(max(good) - min(good)) / m * 100:.3f} %' if len(good) > 1 else '-'
        print(f'| {name} | {a} | ' + ' / '.join(f'{v:,.2f}' for v in good) + (f' (NO READING: {", ".join(bad)})' if bad else '')
              + f' | {m:,.2f} | {sp} |' if m else f'| {name} | {a} | none | - | - |')
xz = {a: mean['xz c0 (reduced)'][a] + mean['xz c1'][a] if mean['xz c0 (reduced)'][a] and mean['xz c1'][a] else None for a in 'PSF'}
GCC = {('F', 'P'): 1.2836, ('S', 'P'): 1.2714, ('F', 'S'): 1.0096}
rows = ['perlbench', 'mcf (reduced)', 'lbm', 'x264', 'imagick', 'nab']
print('\n| stage | F/P | S/P | F/S |'); print('|---|---|---|---|')
q = lambda d, a, b: d[a] / d[b] if d.get(a) and d.get(b) else None
for r in rows: print(f'| {r} | ' + ' | '.join(f'{q(mean[r], a, b):.4f}' if q(mean[r], a, b) else '-' for a, b in GCC) + ' |')
print('| xz (c0 reduced) = c0-red + c1 | ' + ' | '.join(f'{q(xz, a, b):.4f}' if q(xz, a, b) else '-' for a, b in GCC) + ' |')
print('| gcc train01 (b5b2-vkc final, N = 3/3/4) | 1.2836 | 1.2714 | 1.0096 |')
for a, b in GCC:
    rs = [q(mean[r], a, b) for r in rows] + [q(xz, a, b), GCC[(a, b)]]
    if None in rs: print(f'geomean {a}/{b}: incomplete'); continue
    print(f'geomean {a}/{b} over {len(rs)} rows: {math.exp(sum(map(math.log, rs)) / len(rs)):.4f}')
if short: print(f'INCOMPLETE: {short} arm-stage cells have fewer than three readings', file=sys.stderr); sys.exit(2)
