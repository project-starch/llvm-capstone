#!/usr/bin/env python3
"""strad-read.py UART (runtime lane, 2027-01-02): the straddle stage on the board. Needs the stage end, a TOTAL line for every mode with its
registered number of runs, and the broken control firing in every run (rc 3, 2 unit fails each); else NO READING (exit 2). Then prints, per
mode, runs that passed, runs where the check fired, runs that died, and the failed units; and the kernel's trap lines. Exit 0: every mode but
broken is clean. Exit 1: at least one run of another mode failed or died."""
import re, sys
t = open(sys.argv[1], 'rb').read().decode('latin1').replace('\r', '')
RUNS = dict(broken=3, atouch=30, sib=30, plain=30, cold=100, warm=10)
T = {m.group(1): {k: int(v) for k, v in (kv.split('=') for kv in m.group(2).split())} for m in re.finditer(r'^@@STRAD-TOTAL (\w+) (.*)$', t, re.M)}
why = [f'{m}: {T.get(m, {}).get("runs", "absent")} runs, not {n}' for m, n in RUNS.items() if T.get(m, {}).get('runs') != n]
if '@@STRAD-STAGE-END' not in t: why.append('no stage end')
b = T.get('broken', {})
if b and (b['rc3'] != b['runs'] or b['unit_fails'] != 2 * b['runs']): why.append('the broken control did not fire in every run')
for m in RUNS:
    if m in T: d = T[m]; print(f"STRAD {m}: runs {d['runs']} passed {d['rc0']} check-fired {d['rc3']} died {d['other']} unit-fails {d['unit_fails']}")
rc = {}
for m, i, r in re.findall(r'^@@STRAD-RC (\w+) (\d+) rc=(\d+)', t, re.M):
    if r not in ('0', '3'): rc.setdefault(m, {}).setdefault(r, 0); rc[m][r] += 1
print('STRAD exit codes of the dead runs:', rc or 'none')
for l in re.findall(r'^STRAD-FAIL.*$', t, re.M)[:12]: print('  ', l[:200])
for l in [x for x in re.findall(r'^\[.*(?:fault cause|has a handler|unhandled signal).*$', t, re.M)][:12]: print('  ', l[:260])
if why: print('STRAD NO READING:', '; '.join(why)); sys.exit(2)
bad = [m for m in RUNS if m != 'broken' and (T[m]['rc0'] != T[m]['runs'] or T[m]['unit_fails'])]
print('STRAD', 'CLEAN' if not bad else 'FAILS in ' + ', '.join(bad)); sys.exit(1 if bad else 0)
