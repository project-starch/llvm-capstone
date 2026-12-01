#!/usr/bin/env python3
"""suites-read.py CF_UART[,CF_UART...] CS_UART[,CS_UART...]: the b5b2-suites reading (PREREG "Reading"), runtime lane.

Per process (closed by its BENCH-DONE line): the mean cycles over its timed iterations (it=0,1,...; warm-ups it=w*
dropped). Per program and arm: the median over the arm's processes, pooled over the arm's boots. Change = CF / CS - 1.
Geometric mean per subset: BEEBS (all beebs/), upstream (beebs/ without -libc), through malloc (beebs/*-libc), RV8,
CoreMark-derived; 95 % interval by a two-level bootstrap (processes, then iterations within each process), B = 2000.
A program reads only if every process ends BENCH-DONE failed=0 and every iteration's check= equals every other
iteration's check= for that program across both arms; a BENCH-ERROR or VERIFY-FAILED line anywhere fails the boot.
The ctl/ programs (counter controls) are reported, not read. Exit 1 on any failed program or boot, or no data."""
import math, random, re, statistics, sys
from collections import defaultdict

LINE = re.compile(r'BENCH (\S+) it=(\S+) cycles=(\d+) instret=(\d+) \S+ \S+ check=(\S+)')
DONE = re.compile(r'BENCH-DONE (\S+) failed=(\d+)')


def read(paths):
    procs = defaultdict(list)          # program -> [ [cycles of timed iterations], ... ]
    checks = defaultdict(set)
    cur = defaultdict(list)
    bad = []
    for p in paths:
        for l in open(p, errors='replace'):
            if 'BENCH-ERROR' in l or 'VERIFY-FAILED' in l:
                bad.append(f'{p}: {l.strip()[:120]}')
            m = LINE.search(l)
            if m:
                prog, it, cyc, _, chk = m.groups()
                checks[prog].add(chk)
                if not it.startswith('w'):
                    cur[prog].append(int(cyc))
                continue
            m = DONE.search(l)
            if m:
                prog, failed = m.group(1), int(m.group(2))
                if failed:
                    bad.append(f'{p}: {prog} failed={failed}')
                if not cur[prog]:
                    bad.append(f'{p}: {prog} process with no timed iteration')
                procs[prog].append(cur[prog]); cur[prog] = []
    return procs, checks, bad


def subset(prog):
    s, name = prog.split('/', 1)
    out = []
    if s == 'beebs':
        out.append('BEEBS')
        out.append('through malloc' if name.endswith('-libc') else 'upstream')
    elif s == 'rv8':
        out.append('RV8')
    elif s == 'coremark':
        out.append('CoreMark-derived')
    return out


def med(ps):
    return statistics.median(sum(x) / len(x) for x in ps)


def main():
    cf_paths, cs_paths = sys.argv[1].split(','), sys.argv[2].split(',')
    cf, ccf, bcf = read(cf_paths)
    cs, ccs, bcs = read(cs_paths)
    bad = bcf + bcs
    progs = sorted(p for p in set(cf) | set(cs) if not p.startswith('ctl/'))
    if not progs:
        sys.exit('no data')
    ratio, fails = {}, []
    for p in progs:
        if p not in cf or p not in cs:
            fails.append(f'{p}: missing on one arm'); continue
        if len(ccf[p] | ccs[p]) != 1:
            fails.append(f'{p}: check values differ {sorted(ccf[p] | ccs[p])[:4]}'); continue
        ratio[p] = med(cf[p]) / med(cs[p])
    rng = random.Random(20261201)

    def boot(ps):
        out = []
        for _ in ps:
            pr = rng.choice(ps)
            out.append([rng.choice(pr) for _ in pr])
        return out
    groups = defaultdict(list)
    for p in ratio:
        for s in subset(p):
            groups[s].append(p)
    B = 2000
    reps = defaultdict(list)
    for _ in range(B):
        r = {p: med(boot(cf[p])) / med(boot(cs[p])) for p in ratio}
        for s, ps in groups.items():
            reps[s].append(math.exp(sum(math.log(r[p]) for p in ps) / len(ps)))
    print('program\tCF/CS-1 %\tprocs CF\tprocs CS')
    for p in sorted(ratio):
        print(f'{p}\t{100 * (ratio[p] - 1):+.3f}\t{len(cf[p])}\t{len(cs[p])}')
    print()
    print('subset\tn\tgeomean CF/CS-1 %\t95 % interval')
    for s in ('BEEBS', 'upstream', 'through malloc', 'RV8', 'CoreMark-derived'):
        ps = groups.get(s, [])
        if not ps:
            print(f'{s}\t0\tNO DATA'); fails.append(f'{s}: no data'); continue
        g = math.exp(sum(math.log(ratio[p]) for p in ps) / len(ps))
        lo, hi = sorted(reps[s])[int(0.025 * B)], sorted(reps[s])[int(0.975 * B) - 1]
        print(f'{s}\t{len(ps)}\t{100 * (g - 1):+.3f}\t[{100 * (lo - 1):+.3f}, {100 * (hi - 1):+.3f}]')
    for arm, pr in (('CF', cf), ('CS', cs)):
        lo = [sum(x) / len(x) for x in pr.get('ctl/loop', [])]
        em = [sum(x) / len(x) for x in pr.get('ctl/empty', [])]
        print(f'ctl {arm}: loop processes {len(lo)}, empty {len(em)}')
    for b in bad + fails:
        print('FAIL', b)
    print('SUITES-READ', 'FAIL' if bad or fails else 'PASS', f'programs read {len(ratio)} of {len(progs)}')
    sys.exit(1 if bad or fails else 0)


main()
