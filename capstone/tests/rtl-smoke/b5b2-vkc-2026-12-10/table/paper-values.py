#!/usr/bin/env python3
"""paper-values.py: the SPEC values the paper prints, computed from the VC4K-C ("Optimized") track of table.json.

Reads   table.json beside this script (written by vkc-table.py).
Prints  per stage the arm means (s), N, and the ratios against Plain and Full/+Spatial, then the paper's macro values
        (evalSpec*), and writes spec-runtime-optimized.dat in the column layout of the paper's
        generated/spec-runtime/spec-runtime.dat (idx bench plain spatial full spatialraw fullraw).
Rules: only readings the generator accepted (track vkc); a stage missing an arm prints '-' and leaves its macro
undefined (exit 1), never a zero. Ratios are ratios of means; geomeans need all eight stages.
"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = [('perl_fulltest', 'perlbench'), ('gcc_train01', 'gcc'), ('mcf', 'mcf'), ('lbm', 'lbm'), ('x264', 'x264'),
          ('imagick', 'imagick'), ('nab', 'nab'), ('xz', 'xz')]
d = json.load(open(os.path.join(HERE, 'table.json')))
pool = {}
for u in d['used']:
    if u['track'] != 'vkc': continue
    pool.setdefault((u['arm'], u['stage']), []).append(u['time'])
mean = lambda k: (sum(pool[k]) / len(pool[k]), len(pool[k])) if k in pool else (None, 0)
gm = lambda xs: math.exp(sum(math.log(x) for x in xs) / len(xs))
rows, R = [], {'S': {}, 'F': {}, 'T': {}}
print(f"{'stage':10s} {'Plain':>10s} N {'+Spatial':>10s} N {'Full':>10s} N {'S/P':>7s} {'F/P':>7s} {'F/S':>7s}")
for st, name in STAGES:
    (p, np_), (s, ns), (f, nf) = mean(('Plain', st)), mean(('+Spatial', st)), mean(('Full', st))
    sp = s / p if s and p else None; fp = f / p if f and p else None; fs = f / s if f and s else None
    R['S'][name], R['F'][name], R['T'][name] = sp, fp, fs
    fmt = lambda x: f'{x:10.2f}' if x else f"{'-':>10s}"; fr = lambda x: f'{x:7.4f}' if x else f"{'-':>7s}"
    print(f'{name:10s} {fmt(p)} {np_} {fmt(s)} {ns} {fmt(f)} {nf} {fr(sp)} {fr(fp)} {fr(fs)}')
    rows.append((name, p, s, f, sp, fp))
ok = True
for k in ('S', 'F', 'T'):
    v = list(R[k].values())
    R[k]['geomean'] = gm(v) if all(v) else None
    ok &= R[k]['geomean'] is not None
print('geomean   S/P', R['S']['geomean'], ' F/P', R['F']['geomean'], ' F/S', R['T']['geomean'])
pct = lambda r: (r - 1) * 100
F = R['F']
if all(F[n] for _, n in STAGES):
    heavy = [pct(F[n]) for n in ('perlbench', 'gcc', 'mcf')]; other = [pct(F[n]) for n in ('imagick', 'nab', 'xz')]
    print(f"evalSpecFullGeomean {pct(F['geomean']):.1f} %  evalSpecFullHeavyMin {min(heavy):.1f}  evalSpecFullHeavyMax {max(heavy):.1f}"
          f"  evalSpecFullMaxOther {math.ceil(max(other) * 10) / 10:.1f} (rounded up)  lbm {pct(F['lbm']):+.2f}  x264 {pct(F['x264']):+.2f}"
          f"  evalSpecFullMax {math.ceil(max(heavy)):.0f} (rounded up)")
if ok:
    T = R['T']
    print(f"evalSpecOverhead {pct(T['geomean']):.1f} %  mcf {pct(T['mcf']):.1f}  perl {pct(T['perlbench']):.1f}  gcc {pct(T['gcc']):.1f}"
          f"  other max {max(pct(T[n]) for n in ('lbm','x264','imagick','nab','xz')):.1f}"
          f"  evalSpecSpatialGeomean {pct(R['S']['geomean']):.1f}")
with open(os.path.join(HERE, 'spec-runtime-optimized.dat'), 'w') as o:
    o.write('# Optimized (VC4K-C) means from table.json (vkc track); written by paper-values.py\n')
    o.write('idx bench     plain    spatial  full     spatialraw fullraw\n')
    c = lambda x: f'{x:.2f}' if x else 'nan'
    for i, (name, p, s, f, sp, fp) in enumerate(rows):
        o.write(f"{i}   {name:9s} {c(p)} {c(s)} {c(f)} {c(pct(sp)) if sp else 'nan'} {c(pct(fp)) if fp else 'nan'}\n")
    o.write(f"8   geomean   nan nan nan {c(pct(R['S']['geomean'])) if R['S']['geomean'] else 'nan'} {c(pct(F['geomean'])) if F['geomean'] else 'nan'}\n")
sys.exit(0 if ok else 1)
