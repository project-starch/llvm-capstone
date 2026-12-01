#!/usr/bin/env python3
"""ctrgate2.py CAPTURE [--rmax R]: the ctrprobe2 counter gate, v2 (b5b2-suites Amendment 2, compiler lane, 2026-12-01).

ctrprobe2 brackets a two-instruction loop (addi, bnez) of n = 1M, 2M, 4M, 8M iterations with rdinstret/rdcycle, two
repeats per run. With the U-mode counters, a bracket's instret is 2n plus the excess E: what the hart also retires
inside the bracket (the 100 Hz tick's entry, handler body and M-mode path; UART interrupts draining earlier output;
the bracket's own few instructions).

v1 bounded D = E(4M) - E(1M) by 421 x ticks. Board boot 01 (su-b3-20261201T0344-01, uart 158da378526da130) showed
that 421 omitted the tick handler's body: over its 28 complete rows, E = 6,166 + 0.01267 x cycles (3,169 per tick).

v2 bounds every complete bracket by a RATE, and that rate is calibrated on boot 01 only. Boot 01 does not count,
so the constant never comes from a boot it gates. Per bracket:
  - 2n < instret < cycles: the excess is positive, and on this single-issue core instret never exceeds cycles;
  - E / cycles <= RMAX = 0.025. Boot 01's highest bracket reads 0.01819, so RMAX clears it by 37 %. An instret that
    reads the cycle counter reads E / cycles = 1 - 2n / cycles, which is 0.0436 to 0.0651 on boot 01's brackets, so
    RMAX separates it.
Why not a free slope: an aliased counter is linear in cycles too, so a fitted slope would pass it.

Structure: the probe's runs are split on @@CTRPROBE-BEGIN (or KTEST begin). Within a run, a new repeat starts at
each n=1000000 row. The console may splice the run's final row (the SIGILL printk lands inside it), so a row is read
only when it is complete, and each repeat needs complete rows for n = 1M, 2M and 4M. Every run needs two such
repeats and must end in SIGILL (rc=132, or KTEST signal=4) with no "NO TRAP" line. Exit 0 only if every bracket of
every run passes; no data is an ERROR."""
import re, sys
cap = sys.argv[1]
rmax = float(sys.argv[sys.argv.index('--rmax') + 1]) if '--rmax' in sys.argv else 0.025
t = open(cap, 'rb').read().decode(errors='replace').replace('\r', '')
runs = re.split(r'(?=@@CTRPROBE-BEGIN |KTEST begin /ctrprobe)', t)[1:]
ok_all = bool(runs)
if not runs: print('CTRGATE2 ERROR: no ctrprobe run in', cap)
for r in runs:
    m = re.match(r'(?:@@CTRPROBE-BEGIN (\S+ \d+)|KTEST begin (\S+))', r); name = m[1] or m[2]
    rows = [(int(a), int(b), int(c)) for a, b, c in
            re.findall(r'CTR n=(\d+) instret (\d+) \(2n=\d+, excess -?\d+\) cycles (\d+)(?=\s*$|\s*\n)', r, re.M)]
    reps = []
    for row in rows:
        if row[0] == 1000000 or not reps: reps.append([])
        reps[-1].append(row)
    trap = bool(re.search(r'@@CTRPROBE-END \S+ \d+ rc=132|KTEST end /ctrprobe\S* signal=4', r)) and 'NO TRAP' not in r
    good = trap
    full = [rp for rp in reps if {1000000, 2000000, 4000000} <= {x[0] for x in rp}]
    if len(full) < 2:
        good = False; print(f'{name}: {len(full)} repeat(s) with complete 1M/2M/4M rows, need 2')
    worst = 0.0
    for k, rp in enumerate(reps):
        for n, ins, cyc in rp:
            e = ins - 2 * n
            ok = 2 * n < ins < cyc and e / cyc <= rmax
            worst = max(worst, e / cyc if cyc else float('inf'))
            if not ok:
                good = False
                print(f'{name}: repeat {k + 1} n={n:,}: instret {ins:,} cycles {cyc:,} excess {e:+,} '
                      f'rate {e / cyc if cyc else float("nan"):.5f}: FAIL (need 2n < instret < cycles, rate <= {rmax})')
    print(f'{name}: {sum(len(x) for x in reps)} complete brackets in {len(reps)} repeats, highest rate {worst:.5f} '
          f'(<= {rmax}); hpmcounter3 {"trapped (SIGILL)" if trap else "DID NOT TRAP"}; run {"PASS" if good else "FAIL"}')
    ok_all &= good
print('CTRGATE2', 'PASS' if ok_all else 'FAIL')
sys.exit(0 if ok_all else 1)
