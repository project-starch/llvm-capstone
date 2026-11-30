#!/usr/bin/env python3
"""suite-twin-read.py BOOTLOG_CF BOOTLOG_CS STEPS_TSV: the twin replay verdict for b5b2-suites-2026-11-30 Amendment 1.

Every BENCH line is attributed to the process whose @@PERF-BEGIN n .. @@PERF-END n markers enclose it, so the harness's
ids (beebs/<p>, ctl/loop, ...) never need to match steps.tsv's program names. For each boot.log:
  - every step of steps.tsv has its BEGIN and END, the END reads rc=0, and the stage's @@PERF-SU1-DONE line exists;
  - each process prints at least one timed BENCH line, a "BENCH-DONE ... failed=0" line and a "BENCH-INFO ...
    rdcycle_rdinstret=ok" line, and no BENCH-ERROR or VERIFY-FAILED (bench-harness.c:263, :316, :320, :336);
  - every check of a program is one value, across its processes and iterations;
  - every timed BENCH line reads cycles > 0 and instret > 0: the counters are readable;
  - SU-ctrprobe ran: four @@CTRPROBE-END lines (two runs of each binary), each rc=132 (the hpmcounter3 SIGILL), with at
    least 32 CTR lines. The twin is not instruction-exact, so ctrgate.py's slope is NOT required here.
Then, across the two arms, every program's check is equal. Exits 0 only if both arms read and agree; missing data is
an ERROR, never a pass. BENCH lines are matched anywhere in a line, since console output can splice lines."""
import re, sys, csv, collections
if len(sys.argv) != 4: sys.exit('usage: suite-twin-read.py BOOTLOG_CF BOOTLOG_CS STEPS_TSV')
logs, steps_tsv = sys.argv[1:3], sys.argv[3]
steps = list(csv.DictReader(open(steps_tsv), delimiter='\t'))
assert steps, 'no steps'
BENCH = re.compile(r'BENCH (\S+) it=(\S+) cycles=(\d+) instret=(\d+) entries=\d+ ns=-?\d+ check=(0x[0-9a-f]+)( VERIFY-FAILED)?')
res, ok_all = {}, True
for lg, arm in zip(logs, ('CF', 'CS')):
    t = open(lg, 'rb').read().decode(errors='replace').replace('\r', '')
    problems = []
    begin = {int(m[1]): m.end() for m in re.finditer(r'@@PERF-BEGIN (\d+) \S+ B5TL1 \d+ K0', t)}
    end = {int(m[1]): (m.start(), int(m[2])) for m in re.finditer(r'@@PERF-END (\d+) \S+ B5TL1 \d+ K0 rc=(\d+)', t)}
    checks = collections.defaultdict(set); nlines = collections.Counter(); ctl = collections.defaultdict(list)
    for s in steps:
        n, p = int(s['n']), s['program']
        if n not in begin: problems.append(f'step {n} {p}: no BEGIN'); continue
        if n not in end: problems.append(f'step {n} {p}: no END'); continue
        if end[n][1] != 0: problems.append(f'step {n} {p}: rc={end[n][1]}')
        seg = t[begin[n]:end[n][0]]
        bl = list(BENCH.finditer(seg))
        if not bl: problems.append(f'step {n} {p}: no BENCH line')
        for m in bl:
            checks[p].add(m[5]); nlines[p] += 1
            if m[6]: problems.append(f'step {n} {p}: VERIFY-FAILED it={m[2]}')
            if int(m[3]) == 0 or int(m[4]) == 0: problems.append(f'step {n} {p}: counters read 0 it={m[2]}')
            if p in ('ctl-empty', 'ctl-loop'): ctl[p].append(int(m[4]))
        if 'BENCH-ERROR' in seg: problems.append(f'step {n} {p}: BENCH-ERROR')
        if not re.search(r'BENCH-DONE \S+ failed=0\b', seg): problems.append(f'step {n} {p}: no BENCH-DONE failed=0')
        if not re.search(r'BENCH-INFO \S+ source=user-csr rdcycle_rdinstret=ok', seg):
            problems.append(f'step {n} {p}: user counters not ok')
    if '@@PERF-SU1-DONE' not in t: problems.append('no @@PERF-SU1-DONE')
    for p in sorted({s['program'] for s in steps}):
        if len(checks[p]) > 1: problems.append(f'{p}: {len(checks[p])} distinct checks {sorted(checks[p])[:3]}')
    ce = re.findall(r'@@CTRPROBE-END (\S+) (\d+) rc=(\d+)', t)
    if len(ce) != 4 or any(rc != '132' for _, _, rc in ce): problems.append(f'ctrprobe ENDs {ce}')
    if len(re.findall(r'CTR n=\d+ instret \d+', t)) < 32: problems.append('ctrprobe: fewer than 32 CTR lines')
    for c in ('ctl-empty', 'ctl-loop'):
        if not ctl[c]: problems.append(f'{c}: no timed iteration')
    res[arm] = {p: next(iter(v)) for p, v in checks.items() if len(v) == 1}
    print(f'{arm} {lg}: {len(end)} END lines, {sum(1 for e in end.values() if e[1] == 0)} rc=0, {sum(nlines.values())} BENCH lines '
          f'over {len(checks)} programs; ctrprobe ENDs {ce}; ctl-empty instret {ctl["ctl-empty"][:4]}; ctl-loop instret {ctl["ctl-loop"][:4]}')
    print(f'{arm}: {"READS" if not problems else "DOES NOT READ"}' + ('' if not problems else f' ({len(problems)} problems); ' + '; '.join(problems[:12])))
    ok_all &= not problems
diff = sorted(p for p in set(res['CF']) | set(res['CS']) if res['CF'].get(p) != res['CS'].get(p))
print(f'checks equal CF vs CS: {len(set(res["CF"]) & set(res["CS"])) - len([p for p in diff if p in res["CF"] and p in res["CS"]])}'
      f' of {len(steps and {s["program"] for s in steps})} programs' + ('' if not diff else f'; differ or missing {diff[:8]}'))
ok_all &= not diff
print('SUITE-TWIN', 'PASS' if ok_all else 'FAIL')
sys.exit(0 if ok_all else 1)
