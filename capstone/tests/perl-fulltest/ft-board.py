#!/usr/bin/env python3
"""Assemble the perl full-test board result lines and per-arm readings from the nested regrades.
Usage: ft-board.py FULLTESTDIR OUT_RESULTS OUT_SUMMARY. Exit 2 if any registered run's regrade is absent."""
import os, re, sys
F, OUT, SUM = sys.argv[1:4]
# arm, run, regrade dir, board, seal, READ (Z), capture dir under b5b2linux
RUNS = [
 ('CF', 1, 'board-cf1', 1, 'b42c8c644', '2026-12-01 15:09:35Z', 'ftCF-b1-20261201T0919-01-CF-ft'),
 ('CF', 2, 'board-cf2', 1, 'b42c8c644', '2026-12-02 14:44:52Z', 'ftCF2-b1-20261201T1242-01-CF-ft-r2'),
 ('CF', 3, 'board-cf3', 2, 'b42c8c644', '2026-12-03 06:57:05Z', 'ftCF3-b2-20261202T1553-01-CF-ft-r3'),
 ('CS', 1, 'board-cs1', 3, '14f2ef81a', '2026-12-01 15:00:40Z', 'ftCS-b3-20261201T0919'),
 ('CS', 2, 'board-cs2', 3, '14f2ef81a', '2026-12-02 04:59:55Z', 'ftCS2-b3-20261201T1211-01-CS-ft-r2'),
 ('CS', 3, 'board-cs3', 2, '14f2ef81a', '2026-12-03 12:12:39Z', 'ftCS3-b2-20261202T2354-01-CS-ft-r3'),
 ('Plain', 1, 'board-plm1', 2, '8db8f9cda', '2026-12-01 18:49:25Z', 'ftPLM-b2-20261201T1242-01-PLM-ft'),
 ('Plain', 2, 'board-plm2', 2, '8db8f9cda', '2026-12-02 01:26:54Z', 'ftPLM2-b2-20261201T1613-01-PLM-ft-r2'),
 ('Plain', 3, 'board-plm3', 2, '8db8f9cda', '2026-12-03 02:57:29Z', 'ftPLM3-b2-20261201T1613-01-PLM-ft-r3'),
]
P1 = {'CF': 13074.67, 'CS': 13074.67, 'Plain': 10806.0}
out, rows, missing = [], {}, []
out.append('# perl full test on the board, result lines only (nested lane). results-ft.py on each capture, regraded by '
           'this lane; CF/CS by grade-spec-chain-v2.py, Plain by its Plain copy. Paths omitted; captures stay on <hdd>.')
for arm, n, d, brd, seal, rd, cap in RUNS:
    p = os.path.join(F, d, 'results.txt')
    if not os.path.exists(p):
        missing.append(f'{arm} run {n} ({d})'); continue
    t = open(p).read()
    if '/mnt/' in t or '/home/' in t:
        sys.exit(f'absolute path in {p}')
    r = [float(v) for k, v in re.findall(r'^grade: run([01]): rc 0 ([0-9.]+) s', t, re.M)]
    if len(r) != 2:
        sys.exit(f'{p}: expected run0 and run1 times, got {r}')
    rows.setdefault(arm, []).append((n, brd, r[0], r[1]))
    out.append(f'## {arm} run {n}: board {brd}, seal {seal}, READ {rd or "(see NOTES)"}')
    out.append(t.rstrip())
open(OUT, 'w').write('\n'.join(out) + '\n')
s = []
for arm in ('CF', 'CS', 'Plain'):
    rr = sorted(rows.get(arm, []))
    for n, brd, a, b in rr:
        s.append(f'{arm} run {n} board {brd}: makerand {a:,.2f} s, test.pl {b:,.2f} s, stage {a+b:,.2f} s = {(a+b)/P1[arm]:.3f} x P1')
    if len(rr) == 3:
        for name, vals in (('makerand', [x[2] for x in rr]), ('test.pl', [x[3] for x in rr]), ('stage', [x[2]+x[3] for x in rr])):
            m = sum(vals) / 3
            s.append(f'{arm} {name}: mean {m:,.2f} s, spread {(max(vals)-min(vals))/m*100:.3f} %')
means = {a: sum(x[2]+x[3] for x in rows[a]) / 3 for a in rows if len(rows[a]) == 3}
if len(means) == 3:
    s.append(f"ratios of mean stage: CF/Plain {means['CF']/means['Plain']:.4f}, CS/Plain {means['CS']/means['Plain']:.4f}, CF/CS {means['CF']/means['CS']:.4f}")
else:
    s.append('ratios: not stated (fewer than three counted runs in some arm, Amendment 1)')
open(SUM, 'w').write('\n'.join(s) + '\n')
print('\n'.join(s))
if missing:
    print('ABSENT: ' + ', '.join(missing)); sys.exit(2)
