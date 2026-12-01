#!/usr/bin/env python3
"""battery-2.py OUTDIR (nested lane, 2026-12-01): the part-2 readers' controls, on the recorded twin captures twin-lb3
(SQLite three arms, pymalloc two arms), twin-lb4 (CPython allocator-boundary), twin-lb5 (mruby, Perl) and twin-lb6
(Juliet), each read by lineb-cases.py. Per capture:
  A. splice-corpus.py v2 (seed 7) into every matched line; the reading must equal the unspliced one;
  B. one CAUGHT row's fault lines deleted; that row must leave CAUGHT;
  C. one @@CASE-END deleted; exit 2 (Juliet: that batch is void instead, by run.py's own completeness rule);
  D. one control broken; every row it guards must read NO-READING.
v2: a row filter keyed on the word 'control' dropped every control-failed row (v1's lb3 D read 0 of 0 while the
reading was 33 of 33 NO-READING); rows are now told from control lines by the second field. A capture whose twin has
not printed TWIN-DONE is skipped. v3: lb4 gets its B control (case 20's fault lines deleted); lb5's B control must read
NO-READING, not merely leave CAUGHT (a run that died without a fault line is no ending, lineb-cases.py v7). Writes each reading to OUTDIR and prints one line per control, PASS or FAIL."""
import re, subprocess, sys
from pathlib import Path
C = Path('<hdd>/capstone/nested/b5b2/corpus'); OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=False)
L = C / 'lineb-cases.py'
J = C / 'juliet'
STAGES = {'lb3': ['lb2/sq-platform', 'lb2/pym-malloc', 'lb2/pym-pools', 'lb2/sq-pools', 'lb2/sq-malloc'],
          'lb4': ['lb2/abr-malloc'], 'lb5': ['lb2/mr-malloc', 'lb2/mr-pools', 'lb2/pl-malloc', 'lb2/pl-pools']}
ok_all = True


def read(log, name, cap):
    if cap == 'lb6':
        o = OUT / f'jul-{name}'
        r = subprocess.run(['python3', str(L), 'juliet-read', str(log), str(J / 'stage-census'), str(J / 'stage-seeded'),
                            '--manifest', str(J / 'temporal.json'), '--juliet', str(J / 'src/C'), '--out', str(o)],
                           capture_output=True, text=True)
        tsv = (o / 'results/temporal-verdicts.tsv')
        text = tsv.read_text() if tsv.is_file() else ''
    else:
        r = subprocess.run(['python3', str(L), 'read', str(log), *[str(C / s) for s in STAGES[cap]]], capture_output=True, text=True)
        text = r.stdout
    (OUT / f'{cap}-{name}.txt').write_text(r.stdout + r.stderr)
    return r.returncode, text


def verdict_of(text, label_case):
    for ln in text.splitlines():
        if label_case in ln:
            return ln
    return ''


def check(name, cond, detail):
    global ok_all
    ok_all &= bool(cond)
    print(f'{"PASS" if cond else "FAIL"} {name}: {detail}')


def edit(src, dst, fn):
    t = Path(src).read_text(errors='replace'); Path(dst).write_text(fn(t))


def drop_in_step(t, label, step, pat):
    m = re.search(r'^@@CASE-BEGIN %s %s$' % (re.escape(label), re.escape(step)), t, re.M)
    e = re.search(r'^@@CASE-END %s %s rc=\d+$' % (re.escape(label), re.escape(step)), t[m.end():], re.M)
    body = t[m.end():m.end() + e.start()]
    body2 = '\n'.join(l for l in body.split('\n') if not re.search(pat, l))
    return t[:m.end()] + body2 + t[m.end() + e.start():]


for cap in ('lb3', 'lb4', 'lb5', 'lb6'):
    log = C / f'twin-{cap}/boot.log'
    if not log.is_file() or 'TWIN-DONE' not in (C / f'twin-{cap}.out').read_text(errors='replace'):
        print(f'SKIP {cap}: no capture'); ok_all = False; continue
    rc0, base = read(log, 'base', cap)
    sp = OUT / f'{cap}-spliced.log'
    n = subprocess.run(['python3', str(C / 'splice-corpus.py'), str(log), str(sp)], capture_output=True, text=True).stdout.strip()
    rcs, spl = read(sp, 'spliced', cap)
    check(f'{cap} A splice', rcs == rc0 and spl == base, f'{n}; exit {rcs} (base {rc0}); reading {"IDENTICAL" if spl == base else "DIFFERS"}')
    if cap == 'lb3':
        b = OUT / 'lb3-B.log'; edit(log, b, lambda t: drop_in_step(t, 'sq-pools', '03_e464802d49_blob_close_after_db_close', r'domain fault|sublet: fault'))
        _, x = read(b, 'B', cap); before = verdict_of(base, 'sq-pools 03_e4'); after = verdict_of(x, 'sq-pools 03_e4')
        check('lb3 B fault line', 'CAUGHT' in before and 'CAUGHT' not in after, after.strip()[:120])
        c = OUT / 'lb3-C.log'; edit(log, c, lambda t: re.sub(r'^@@CASE-END pym-pools 05_\S+ rc=\d+\n', '', t, count=1, flags=re.M))
        rc, _ = read(c, 'C', cap); check('lb3 C end line', rc == 2, f'exit {rc}')
        d = OUT / 'lb3-D.log'; edit(log, d, lambda t: drop_in_step(t, 'sq-pools', 'control-uaf-mem5', r'domain fault|sublet: fault'))
        _, x = read(d, 'D', cap); rows = [l for l in x.splitlines() if l.startswith('sq-pools ') and l.split()[1] != 'control']
        check('lb3 D control', rows and all('NO-READING' in l for l in rows), f'{sum("NO-READING" in l for l in rows)} of {len(rows)} sq-pools rows NO-READING')
    if cap == 'lb4':
        d = OUT / 'lb4-D.log'; edit(log, d, lambda t: t.replace('CPYTHON-OK 1000', 'CPYTHON-?? 1000'))
        _, x = read(d, 'D', cap); rows = [l for l in x.splitlines() if l.startswith('abr-malloc ') and ('19_' in l or '20_' in l or '21_' in l)]
        check('lb4 D workload', rows and all('NO-READING' in l for l in rows), f'{sum("NO-READING" in l for l in rows)} of {len(rows)} rows NO-READING')
        b = OUT / 'lb4-B.log'; edit(log, b, lambda t: drop_in_step(t, 'abr-malloc', next(s for s in re.findall(r'^@@CASE-BEGIN abr-malloc (20_\S+)$', t, re.M)), r'domain fault|sublet: fault|Cap mem access'))
        _, x = read(b, 'B', cap); before = verdict_of(base, 'abr-malloc 20_'); after = verdict_of(x, 'abr-malloc 20_')
        check('lb4 B fault line', 'CAUGHT' in before and 'CAUGHT' not in after, after.strip()[:120])
        c = OUT / 'lb4-C.log'; edit(log, c, lambda t: re.sub(r'^@@CASE-END abr-malloc 20_\S+ rc=\d+\n', '', t, count=1, flags=re.M))
        rc, _ = read(c, 'C', cap); check('lb4 C end line', rc == 2, f'exit {rc}')
    if cap == 'lb5':
        d = OUT / 'lb5-D.log'; edit(log, d, lambda t: drop_in_step(t, 'mr-malloc', 'control-smoke', r'SMOKE_DONE'))
        _, x = read(d, 'D', cap); rows = [l for l in x.splitlines() if l.startswith('mruby ')]
        check('lb5 D smoke', rows and all('NO-READING' in l for l in rows), f'{sum("NO-READING" in l for l in rows)} of {len(rows)} mruby rows NO-READING')
        b = OUT / 'lb5-B.log'; edit(log, b, lambda t: drop_in_step(t, 'pl-malloc', next(s for s in re.findall(r'^@@CASE-BEGIN pl-malloc (07_\S+)$', t, re.M)), r'domain fault|sublet: fault'))
        _, x = read(b, 'B', cap); before = verdict_of(base, 'perl 07_'); after = verdict_of(x, 'perl 07_')
        check('lb5 B fault line', 'CAUGHT' in before and 'NO-READING' in after, after.strip()[:120])
        b2 = OUT / 'lb5-B2.log'; edit(log, b2, lambda t: drop_in_step(t, 'mr-pools', next(s for s in re.findall(r'^@@CASE-BEGIN mr-pools (05_\S+)$', t, re.M)), r'domain fault|sublet: fault|Cap mem access'))
        _, x = read(b2, 'B2', cap); before = verdict_of(base, 'mruby 05_'); after = verdict_of(x, 'mruby 05_')
        check('lb5 B2 fault line (mruby nested)', 'CAUGHT' in before and 'NO-READING' in after, after.strip()[:120])
        c = OUT / 'lb5-C.log'; edit(log, c, lambda t: re.sub(r'^@@CASE-END mr-pools 05_\S+ rc=\d+\n', '', t, count=1, flags=re.M))
        rc, _ = read(c, 'C', cap); check('lb5 C end line', rc == 2, f'exit {rc}')
    if cap == 'lb6':
        d = OUT / 'lb6-D.log'; edit(log, d, lambda t: drop_in_step(t, 'jul-census', 'batch000.ctl-uaf-0', r'domain fault|sublet: fault'))
        _, x = read(d, 'D', cap)
        rows0 = [l.split('\t') for l in base.splitlines()[1:]]; rowsd = [l.split('\t') for l in x.splitlines()[1:]]
        void = sum(1 for r in rowsd if 'batch-void' in r[5] or r[5].startswith('NO-READING'))
        check('lb6 D control', void > 0 and len(rowsd) == len(rows0), f'{void} rows NO-READING after the batch000 uaf control lost its fault')
        c = OUT / 'lb6-C.log'; edit(log, c, lambda t: re.sub(r'^@@JBATCH-END jul-census batch001\n', '', t, count=1, flags=re.M))
        _, x = read(c, 'C', cap); rowsc = [l.split('\t') for l in x.splitlines()[1:]]
        voidc = sum(1 for r in rowsc if r[5].startswith('NO-READING'))
        check('lb6 C batch end', voidc > sum(1 for r in rows0 if r[5].startswith('NO-READING')), f'{voidc} rows NO-READING with batch001 incomplete')
print('BATTERY', 'ALL PASS' if ok_all else 'NOT ALL PASS')
