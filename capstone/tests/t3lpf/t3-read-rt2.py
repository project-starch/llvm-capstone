#!/usr/bin/env python3
"""t3-read-rt.py CAPTURE REFCAPTURE [CAPTURE2 REFCAPTURE2] (nested lane, 2026-12-14): Table 3's run-time reading on the
Optimized footing, which has no tick log. For each stage (@@SPEC-STAGE t3-<app>) and each of its commands u1 p1 p2 u2:
rc and run time from @@SPEC-END (up1 - up0, /proc/uptime), and the output graded against the reference capture's same
stage and command: the @@B5-OUT sha256 and every @@B5-CHECK / @@B5-ORACLE line, as a set (SQLite: the oracle lines only,
and at least one, since its st.out carries timings). The pair's change is
mean(p1, p2) / mean(u1, u2) - 1; the repeat spreads are |u1-u2|/mean and |p1-p2|/mean. A second CAPTURE/REFCAPTURE pair
joins a stage split across two boots (cpython-a/-b, php-a/-b: the title's -a/-b suffix is dropped).
Lines are matched anywhere in a console line (re.search), so a kernel line spliced before a marker does not hide it.
The @@T3-WARMUP-* run is reported and never counted.
Boot checks per capture: 'okTRAPTEST: control smoke.dom rc=7' (else VOID), 'TRAPTEST: done', no 'watchdog killed',
and every 'sublet: fault' line is listed.
v2 (2026-12-14): the commands required of a stage are those the REFERENCE has for it (all four of u1 p1 p2 u2 that it
carries), so one half of a split stage (php-a: u1 p1; php-b: p2 u2) grades alone against its own twin half; the PAIR
line still needs all four, i.e. a joined call. A reference with no command for a stage the capture has, or the reverse,
is missing data (exit 2). On a whole stage v2 reads exactly as v1 (t3-read-rt.py 7f33fa7f).
Exit 0: every command present, rc as the reference's, every output SAME. Exit 1: a DIFFERS, an rc mismatch, VOID or a
fault. Exit 2: a missing command or marker (no data is an error, not a zero)."""
import re, sys
from statistics import mean

END = re.compile(r'@@SPEC-END (\d+) run (\S+) 0 rc=(-?\d+) up0=([\d.]+) up1=([\d.]+)')
STG = re.compile(r'@@SPEC-STAGE (t3-[\w-]+) arms=')
OUT = re.compile(r'@@B5-OUT (\S+) sha256=([0-9a-f]{64}) bytes=(\d+)')
CHK = re.compile(r'@@B5-(?:CHECK|ORACLE) (\S+) (.*)$')
WUP = re.compile(r'@@T3-WARMUP-END w0 rc=(-?\d+) up0=([\d.]+) up1=([\d.]+)')
FLT = re.compile(r'sublet: fault (cause=\S+ pc=\S+).*?comm=(\S+)')


def parse(path):
    txt = open(path, 'rb').read().decode('latin1')
    st = None; cmds = {}; warm = []; faults = []
    for ln in txt.splitlines():
        m = STG.search(ln)
        if m:
            st = re.sub(r'-[ab]$', '', m.group(1)); continue
        m = END.search(ln)
        if m and st:
            cmds.setdefault((st, m.group(2)), {'checks': set()}).update(rc=int(m.group(3)), t=float(m.group(5)) - float(m.group(4)))
            continue
        m = OUT.search(ln)
        if m and st:
            cmds.setdefault((st, m.group(1)), {'checks': set()}).update(sha=m.group(2), bytes=int(m.group(3))); continue
        m = CHK.search(ln)
        if m and st:
            cmds.setdefault((st, m.group(1)), {'checks': set()})['checks'].add(m.group(2).rstrip()); continue
        m = WUP.search(ln)
        if m and st:
            warm.append((st, int(m.group(1)), float(m.group(3)) - float(m.group(2)))); continue
        m = FLT.search(ln)
        if m:
            faults.append(m.group(1) + ' comm=' + m.group(2))
    boot = {'control': 'okTRAPTEST: control smoke.dom rc=7' in txt, 'done': 'TRAPTEST: done' in txt,
            'killed': 'watchdog killed' in txt}
    return cmds, warm, faults, boot


args = sys.argv[1:]
if not args or len(args) % 2:
    sys.exit(__doc__)
cmds, ref, warm, bad, missing = {}, {}, [], 0, 0
for cap, rc in zip(args[::2], args[1::2]):
    c, w, f, b = parse(cap); r = parse(rc)[0]
    print(f'CAPTURE {cap}: control {"ok" if b["control"] else "MISSING"}, done {b["done"]}, watchdog-killed {b["killed"]}, '
          f'faults {len(f)}; REF {rc}')
    for x in f: print(f'  FAULT {x}')
    if not b['control']: print('  VOID: no control line'); bad += 1
    if not b['done']: print('  INCOMPLETE: no TRAPTEST: done'); missing += 1
    if b['killed'] or f: bad += 1
    cmds.update(c); ref.update(r); warm += w
for st, rcw, t in warm:
    print(f'WARMUP {st} rc={rcw} run {t:.2f} s (not counted)')
stages = sorted({s for s, _ in cmds} | {s for s, _ in ref})
if not stages:
    print('no @@SPEC-STAGE t3-* with commands found'); sys.exit(2)
for st in stages:
    tt = {}
    want = [n for n in ('u1', 'p1', 'p2', 'u2') if (st, n) in ref]
    if not want or not any((st, n) in cmds for n in ('u1', 'p1', 'p2', 'u2')):
        print(f'STAGE {st} present in only one of capture and reference'); missing += 1; continue
    for n in want:
        c, r = cmds.get((st, n)), ref.get((st, n))
        if not c or 't' not in c or 'sha' not in c:
            print(f'CMD {st} {n} MISSING'); missing += 1; continue
        if not r or 'sha' not in r:
            print(f'CMD {st} {n} no reference command'); missing += 1; continue
        # SQLite's st.out carries its timings, so it is graded by its STUDY-ORACLE lines alone (as t3-read-board.py does).
        same = (st == 't3-sqlite' or c['sha'] == r['sha']) and c['checks'] == r['checks'] and (st != 't3-sqlite' or len(c['checks']) > 0)
        rcok = c['rc'] == r.get('rc')
        print(f'OUTPUT {st} {n} {"SAME" if same else "DIFFERS"} as the reference (sha {c["sha"][:16]}, {len(c["checks"])} graded lines)')
        print(f'CMD {st} {n} rc={c["rc"]}{"" if rcok else " (reference rc=%s: MISMATCH)" % r.get("rc")} run {c["t"]:.2f} s')
        if not same or not rcok: bad += 1
        tt[n] = c['t']
    if len(tt) == 4:
        u, p = mean([tt['u1'], tt['u2']]), mean([tt['p1'], tt['p2']])
        print(f'PAIR {st} run time: stock {u:.2f} protected {p:.2f} change {100 * (p / u - 1):+.3f} % '
              f'(repeat spread stock {100 * abs(tt["u1"] - tt["u2"]) / u:.3f} %, protected {100 * abs(tt["p1"] - tt["p2"]) / p:.3f} %)')
print('END', 'ok' if not bad and not missing else f'bad={bad} missing={missing}')
sys.exit(2 if missing else 1 if bad else 0)
