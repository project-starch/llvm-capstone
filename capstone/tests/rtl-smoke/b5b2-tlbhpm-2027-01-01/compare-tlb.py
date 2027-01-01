#!/usr/bin/env python3
"""compare-tlb.py F_PREFIX P_PREFIX: the tlbhpm readings side by side. For each stage read on both arms (F = Full, P = Plain) prints
cycles, instret, and per event the count, the F/P ratio and F - P; then the front-end and TLB levers' value by the PREREG's rule:
G(c) = R - (Cf - c*Mf)/(Cp - c*Mp), in points of Full/Plain, for the ITLB, the DTLB and both, at c = 12, 15, 20 and 40 cycles per miss.
A stage missing on either arm prints MISSING and sets the exit status; never a ratio from one arm."""
import glob, re, sys
def load(pre):
    d = {}
    for h in sorted(glob.glob(pre + '-*-TLB*.hpm.txt')):
        t = open(h).read(); m = re.search(r'HPMFW ev=([\d,]+)', t)
        if not m: continue
        evs = m.group(1).split(',')
        for s, c, i, rest in re.findall(r'^  (\S+): cycles=(\d+) instret=(\d+) ipc=\S+ (.*)$', t, re.M):
            if s == 'idle': continue
            g = re.search(r'-TLB[FP]-(\w+)\.hpm', h).group(1)
            k = s.split('-', 1)[1] + ('(ft)' if g == 'ft' else '')
            d[k] = {'cyc': int(c), 'ins': int(i), **{int(e): int(v) for e, v in zip(evs, re.findall(r'ev\d+=(\d+)', rest))}}
    return d
F, P = load(sys.argv[1]), load(sys.argv[2]); bad = 0
N = {1: 'L1I miss', 2: 'L1D miss', 3: 'ITLB miss', 4: 'DTLB miss', 10: 'mispredict', 15: 'fetch-empty cyc'}
if not F and not P: print('NO DATA'); sys.exit(1)
for s in sorted(set(F) | set(P)):
    if s not in F or s not in P: print(f'{s}: MISSING on', 'F' if s not in F else 'P'); bad = 1; continue
    f, p = F[s], P[s]; R = f['cyc'] / p['cyc']
    print(f"{s}: cycles F {f['cyc']} P {p['cyc']} F/P {R:.4f}; instret F/P {f['ins'] / p['ins']:.4f}")
    for e in N: print(f"   {N[e]:16s} F {f[e]:>14d} ({1000 * f[e] / f['ins']:.3f}/ki) P {p[e]:>14d} ({1000 * p[e] / p['ins']:.3f}/ki) F/P {f[e] / p[e]:.3f}  F-P {f[e] - p[e]}")
    for nm, es in (('ITLB', (3,)), ('DTLB', (4,)), ('both', (3, 4))):
        mf, mp = sum(f[e] for e in es), sum(p[e] for e in es)
        print(f"   G {nm}: " + ' '.join(f"c={c}: {100 * (R - (f['cyc'] - c * mf) / (p['cyc'] - c * mp)):+.2f} pt" for c in (12, 15, 20, 40)))
sys.exit(bad)
