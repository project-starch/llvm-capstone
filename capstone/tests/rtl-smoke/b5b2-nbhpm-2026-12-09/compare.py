#!/usr/bin/env python3
"""compare.py RUN_PREFIX_F RUN_PREFIX_S RUN_PREFIX_P: per stage, the nbhpm readings of the three arms side by side.
For each boot NN-HPM<a>-<g> reads <prefix>-NN-HPM<a>-<g>.hpm.txt (hpm-stage.py output) and .grade.txt (timed run).
Prints window ratios (cycles, instret, CPI) against Plain, the instruction share ln(I)/ln(C), misses per ki, the share of
cycles in tag phases (ev28) and lifetime-table walks (ev30), record accesses per ki (ev31), issue stalls per kc, and
the timed-run ratio from the graders. A stage missing on any arm prints MISSING, never a ratio."""
import glob, math, re, sys
def load(prefix):
    d = {}
    for h in sorted(glob.glob(prefix + '-*.hpm.txt')):
        t = open(h).read()
        evs = re.search(r'HPMFW ev=([\d,]+)', t).group(1).split(',')
        g = open(h[:-len('.hpm.txt')] + '.grade.txt').read()
        for m in re.finditer(r'^  (\S+): cycles=(\d+) instret=(\d+) ipc=\S+ (.*)$', t, re.M):
            name, cyc, ins, rest = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
            if name == 'idle': continue
            ev = {f'ev{e}': int(v) for e, v in zip(evs, re.findall(r'ev\d+=(\d+)', rest))}
            st = name.split('-', 1)[1]
            tm = re.search(r'^S ' + re.escape(name) + r' PASS.*\n(?:    .*\n)*?    run0: rc 0 ([\d.]+) s', g, re.M)
            d[st] = dict(cyc=cyc, ins=ins, t=float(tm.group(1)) if tm else None, **ev)
    return d
F, S, P = (load(p) for p in sys.argv[1:4])
bad = 0
for st in sorted(set(F) | set(S) | set(P)):
    if not (st in F and st in S and st in P):
        print(f'{st}: MISSING on', ''.join(a for a, x in zip('FSP', (F, S, P)) if st not in x)); bad = 1; continue
    f, s, p = F[st], S[st], P[st]
    def row(a, n):
        c, i = a['cyc'] / p['cyc'], a['ins'] / p['ins']
        sh = math.log(i) / math.log(c) if abs(math.log(c)) > 1e-4 else float('nan')
        tr = a['t'] / p['t'] if a['t'] and p['t'] else float('nan')
        return (f"  {n}/P: timed {tr:.4f} window cycles {c:.4f} instret {i:.4f} CPI {c / i:.4f} instr-share {sh:.2f}"
                f" | L1I/ki {1000 * a['ev1'] / a['ins']:.3f} L1D/ki {1000 * a['ev2'] / a['ins']:.3f} stall/kc {1000 * a['ev22'] / a['cyc']:.1f}"
                + (f" tag-phase {100 * a['ev28'] / a['cyc']:.2f}%" if 'ev28' in a else '')
                + (f" walk-cycles {100 * a['ev30'] / a['cyc']:.4f}% rec/ki {1000 * a['ev31'] / a['ins']:.3f}" if 'ev30' in a else ''))
    print(f"{st}: Plain timed {p['t']} s, window {p['cyc']} cycles; L1I/ki {1000 * p['ev1'] / p['ins']:.3f} L1D/ki {1000 * p['ev2'] / p['ins']:.3f} stall/kc {1000 * p['ev22'] / p['cyc']:.1f}")
    print(row(f, 'F')); print(row(s, 'S'))
sys.exit(bad)
