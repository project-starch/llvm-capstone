#!/usr/bin/env python3
"""apply-paper.py PAPER_WORKTREE: put the Optimized (VC4K-C) SPEC numbers into the paper (nested-allocators-paper).

Reads table.json beside this script (vkc track) and ports.json (the own-allocator port readings: gcc stock / fix / pool
and perl stock / sv-heads run seconds). Refuses (exit 2) if any of the eight stages lacks Full, +Spatial or Plain,
or if a port reading is missing. Writes, in the paper worktree:
  - generated/spec-runtime/spec-runtime.dat and spec-own-allocator.dat: Optimized means and ratios (Fig. 8);
    the P1 files are kept as spec-runtime-p1.dat / spec-own-allocator-p1.dat and the appendix figure reads those;
  - macros/results.tex: the evalSpec* values Fig. 8's text prints, each with a comment naming its inputs.
Text edits are made by hand in the PR; this script touches data and macro values only.
"""
import json, math, os, re, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__)); W = sys.argv[1]
ST = [('perl_fulltest', 'perlbench'), ('gcc_train01', 'gcc'), ('mcf', 'mcf'), ('lbm', 'lbm'), ('x264', 'x264'),
      ('imagick', 'imagick'), ('nab', 'nab'), ('xz', 'xz')]
d = json.load(open(os.path.join(HERE, 'table.json'))); pool = {}
for u in d['used']:
    if u['track'] == 'vkc': pool.setdefault((u['arm'], u['stage']), []).append(u['time'])
M = {}
for s, n in ST:
    for a in ('Plain', '+Spatial', 'Full'):
        v = pool.get((a, s))
        if not v: sys.exit(f'apply-paper: NO DATA for {a} {n}; nothing written')
        M[(a, n)] = (sum(v) / len(v), len(v))
P = json.load(open(os.path.join(HERE, 'ports.json')))
for k in ('gcc_stock', 'gcc_fix', 'gcc_pool', 'perl_stock', 'perl_heads'):
    if not P.get(k): sys.exit(f'apply-paper: NO DATA for port {k}; nothing written')
gm = lambda xs: math.exp(sum(math.log(x) for x in xs) / len(xs)); pct = lambda r: (r - 1) * 100
FP = {n: M[('Full', n)][0] / M[('Plain', n)][0] for _, n in ST}
SP = {n: M[('+Spatial', n)][0] / M[('Plain', n)][0] for _, n in ST}
FS = {n: M[('Full', n)][0] / M[('+Spatial', n)][0] for _, n in ST}
gcc_cost = P['gcc_pool'] / P['gcc_fix']; perl_cost = P['perl_heads'] / P['perl_stock']
own = {'gcc': FP['gcc'] * gcc_cost, 'perlbench': FP['perlbench'] * perl_cost}
G = W + '/generated/spec-runtime'
for f in ('spec-runtime.dat', 'spec-own-allocator.dat'):
    p1 = f.replace('.dat', '-p1.dat')
    if not os.path.exists(f'{G}/{p1}'): shutil.copy(f'{G}/{f}', f'{G}/{p1}')
with open(f'{G}/spec-runtime.dat', 'w') as o:
    o.write('# SPEC CPU2017 C benchmarks, test inputs (gcc: train input train01), run time in seconds on the FPGA at 25 MHz.\n'
            '# Optimized configuration (b5b2-vkc-2026-12-10, runtime/b5b2-linux): Full on vc4k e4040462f, +Spatial on nb-spatial\n'
            '#   282cbfa6b, Plain on nb-plain 02aef4d75; all three with the Sstc timer; lp64d natives with the parity options.\n'
            '# Means over the runs of each build (Full 2-3, +Spatial 1, Plain 1-3); spatialraw, fullraw: change against Plain in %.\n'
            '# The P1 data of the submitted version: spec-runtime-p1.dat (the appendix figure reads it).\n')
    o.write('idx bench     plain    spatial  full     spatialraw fullraw\n')
    for i, (_, n) in enumerate(ST):
        o.write(f"{i}   {n:9s} {M[('Plain', n)][0]:.2f} {M[('+Spatial', n)][0]:.2f} {M[('Full', n)][0]:.2f} "
                f"{pct(SP[n]):.2f} {pct(FP[n]):.2f}\n")
    o.write(f"8   geomean   nan nan nan {pct(gm(SP.values())):.2f} {pct(gm(FP.values())):.2f}\n")
with open(f'{G}/spec-own-allocator.dat', 'w') as o:
    o.write('# Own allocators also protected (Optimized; b5b2-vkc Amendments 3-4): gcc pool / fix-only, perl sv-heads / stock,\n'
            '#   each pair in one board session on vc4k; ownmeas = Full/Plain x that cost, in %.\n')
    o.write('idx bench fullraw ownraw ownmeas\n')
    o.write(f"0   perlbench   {pct(FP['perlbench']):.2f}   {pct(perl_cost):.2f}   {pct(own['perlbench']):.2f}\n")
    o.write(f"1   gcc   {pct(FP['gcc']):.2f}   {pct(gcc_cost):.2f}   {pct(own['gcc']):.2f}\n")
heavy = [pct(FP[n]) for n in ('perlbench', 'gcc', 'mcf')]
other = [pct(FP[n]) for n in ('imagick', 'nab', 'xz')]
up1 = lambda x: math.ceil(x * 10 - 1e-9) / 10
hms = lambda s: f"{int(s // 3600)}\\,h~{int(s % 3600 // 60)}\\,min"
plain = {n: M[('Plain', n)][0] for _, n in ST}
V = {
 'evalSpecSpatialGeomean': f"{pct(gm(SP.values())):.1f}\\,\\%", 'evalSpecFullGeomean': f"{pct(gm(FP.values())):.1f}\\,\\%",
 'evalSpecFullHeavyMin': f"{min(heavy):.1f}\\,\\%", 'evalSpecFullHeavyMax': f"{max(heavy):.1f}\\,\\%",
 'evalSpecFullMaxOther': f"{up1(max(other)):.1f}\\,\\%", 'evalSpecFullMax': f"{math.ceil(max(heavy))}\\,\\%",
 'evalSpecOverhead': f"{pct(gm(FS.values())):.1f}\\,\\%", 'evalSpecTemporalMcf': f"{pct(FS['mcf']):.1f}\\,\\%",
 'evalSpecTemporalPerl': f"{pct(FS['perlbench']):.1f}\\,\\%", 'evalSpecTemporalGcc': f"{pct(FS['gcc']):.1f}\\,\\%",
 'evalSpecTemporalOtherMax': f"{up1(max(pct(FS[n]) for n in ('lbm', 'x264', 'imagick', 'nab', 'xz'))):.1f}\\,\\%",
 'evalSpecGccPool': f"{pct(gcc_cost):.1f}\\,\\%", 'evalSpecGccPoolTotal': f"{round(pct(own['gcc']))}\\,\\%",
 'evalSpecPerlOwn': f"{pct(perl_cost):.1f}\\,\\%", 'evalSpecPerlOwnTotal': f"{round(pct(own['perlbench']))}\\,\\%",
 'evalSpecPlainMin': f"{round(min(plain.values()))}\\,s", 'evalSpecPlainMax': hms(max(plain.values())),
}
R = W + '/macros/results.tex'; t = open(R).read()
for k, v in V.items():
    pat = re.compile(r'(\\newcommand\{\\' + k + r'\}\{)([^}]*?)(\\xspace\})')
    if len(pat.findall(t)) != 1: sys.exit(f'apply-paper: macro {k} not found exactly once in {R}')
    t = pat.sub(lambda m: m.group(1) + v + m.group(3), t)
open(R, 'w').write(t)
print(json.dumps({k: v for k, v in V.items()}, indent=1))
print('F/P', {n: round(r, 4) for n, r in FP.items()}); print('S/P', {n: round(r, 4) for n, r in SP.items()})
print('F/S', {n: round(r, 4) for n, r in FS.items()}); print('own', {n: round(r, 4) for n, r in own.items()},
      'costs gcc', round(gcc_cost, 4), 'perl', round(perl_cost, 4))
