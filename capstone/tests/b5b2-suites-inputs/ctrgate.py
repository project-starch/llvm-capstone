#!/usr/bin/env python3
"""ctrgate.py CAPTURE [--per-tick N] [--clock HZ]: the ctrprobe2 gate of b5b2-suites-2026-11-30 on one capture.

The probe (c4/kernels/ktest/ctr/ctrprobe2.c) brackets a two-instruction loop (addi, bnez) of n = 1M, 2M, 4M, 8M
iterations with rdinstret/rdcycle, twice per run. In the process's own context instret also counts every instruction the
hart retires inside the bracket outside the program: the kernel's tick entry and the M-mode timer path. So for one
repeat, with d(n) the instret delta over the n-iteration bracket:
    D = d(4M) - d(1M) = 6,000,000 + (k4 - k1)
where the bracket's own fixed cost cancels and k is the kernel and M-mode work inside that bracket. The rule:
    |D - 6,000,000| <= PER_TICK x (T1 + T4),   T = ceil(cycles / (CLOCK / 100)) + 1
the most ticks a region of that many cycles can span at HZ = 100. PER_TICK = 421 (ticklog v3: 170 on the kernel entry,
251 on the M-mode MTI path). A repeat passes only if the rule holds. The probe's run must also end with SIGILL
(@@CTRPROBE-END ... rc=132, or KTEST signal=4) after its "must trap" line, with no "NO TRAP" line: a counter that
scounteren does not enable traps, so a value read from cycle or instret comes from an enabled counter, never a silent 0.
Prints every repeat and a verdict per binary; exits 0 only if every repeat of every binary passes and every run traps."""
import re, sys, math
cap = sys.argv[1]
per_tick = float(sys.argv[sys.argv.index('--per-tick') + 1]) if '--per-tick' in sys.argv else 421
clock = float(sys.argv[sys.argv.index('--clock') + 1]) if '--clock' in sys.argv else 25e6
t = open(cap, 'rb').read().decode(errors='replace').replace('\r', '')
# runs: split on the begin markers of either harness (board stage or KTEST init)
runs = re.split(r'(?=@@CTRPROBE-BEGIN |KTEST begin /ctrprobe)', t)[1:]
ok_all = bool(runs)
for r in runs:
    name = re.match(r'(?:@@CTRPROBE-BEGIN (\S+ \d+)|KTEST begin (\S+))', r)
    name = name[1] or name[2]
    rows = [(int(m[1]), int(m[2]), int(m[3])) for m in re.finditer(r'CTR n=(\d+) instret (\d+) \(2n=\d+, excess -?\d+\) cycles (\d+)', r)]
    trap = bool(re.search(r'@@CTRPROBE-END \S+ \d+ rc=132|KTEST end /ctrprobe\S* signal=4', r)) and 'NO TRAP' not in r
    reps = [rows[i:i + 4] for i in range(0, len(rows), 4)]
    good = trap and len(reps) >= 1
    for rep in reps:
        d = {n: (ins, cyc) for n, ins, cyc in rep}
        if 1000000 not in d or 4000000 not in d: good = False; print(f'{name}: repeat lacks n=1M or 4M'); continue
        D = d[4000000][0] - d[1000000][0]
        T = [math.ceil(d[n][1] / (clock / 100)) + 1 for n in (1000000, 4000000)]
        tol = per_tick * sum(T); res = D - 6000000; p = abs(res) <= tol
        good &= p
        print(f'{name}: D = {D:,}  residual {res:+,}  ticks <= {T[0]}+{T[1]}  tolerance {tol:,.0f}  {"PASS" if p else "FAIL"}')
    print(f'{name}: hpmcounter3 {"trapped (SIGILL)" if trap else "DID NOT TRAP"}; binary {"PASS" if good else "FAIL"}')
    ok_all &= good
print('CTRGATE', 'PASS' if ok_all else 'FAIL')
sys.exit(0 if ok_all else 1)
