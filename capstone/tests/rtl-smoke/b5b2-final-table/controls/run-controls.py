#!/usr/bin/env python3
"""run-controls.py: positive and negative controls for gen-table.py. Prints one 'CONTROL <name>: PASS|FAIL ...' line per check
and exits 1 if any FAILs. The real $CAPSTONE_HDD/b5b2linux is only READ: the negative controls run in a mirror
(controls/mirror/b5b2linux = a symlink to every real entry, plus fabricated sessions), never in the real directory.

  positive  gbF-b1-20261203T1628's 12 boots: every stage time and uart sha16 equal to references.json 'controls' (the
            gapbatch RESULTS table), and the lead's values (makerand (a) 263.83, 263.71; g1b (a) lbm 998.19, nab 720.02,
            xz 4594.49, mcf 6261.89; gtr (a) 1887.02, (b) 1877.34); the campaign constituents re-sum to the copied means
            (the full-test sum rule: makerand + test.pl over ftCF*/ftCS*/ftPLM* = 13,689.40 / 13,230.42 / 9,987.33).
  A         a fabricated nb Full g4mk boot with C=ok and PASS IS counted (300.00 s) and, with the configured nb Plain
            session absent, its F/P cell prints '—' and that session is reported as having no files;
  B         the same file with C=FAILED is excluded with the control as its reason, and no nb cell carries a value;
  C         adding a fabricated nb Plain g4mk boot (250.00 s) fills the cell with 1.200, so '—' in A was the missing data;
  D         a Capstone full-test MISS (a copy of ftCF3's capture) is accepted through the read gate (13,690.54 s), and is
            excluded once its .ft-read-gate.txt says FAIL;
  E         a PASS block with no runK line is an ERROR (exit 1), not a zero;
  F         a non-full-test MISS is excluded;
  G         a grade file in an unconfigured session whose name starts with a watch prefix is reported.
"""
import getpass, json, os, shutil, subprocess, sys

HDD = os.environ.get('CAPSTONE_HDD') or f'/mnt/hdd/{getpass.getuser()}/capstone'   # unset: this account's capstone root
HERE = os.path.dirname(os.path.abspath(__file__))
FT = os.path.dirname(HERE)
GEN = os.path.join(FT, 'gen-table.py')
REAL = os.path.join(HDD, 'b5b2linux')
MIR = os.path.join(HERE, 'mirror')
OUT = os.path.join(HERE, 'out')
fails = []


LOGLINES = []
def check(name, ok, detail):
    line = f'CONTROL {name}: {"PASS" if ok else "FAIL"} {detail}'
    print(line); LOGLINES.append(line)
    if not ok: fails.append(name)


def gen(hdd, sessions, tag):
    os.makedirs(os.path.join(OUT, tag), exist_ok=True)
    out = os.path.join(OUT, tag, 'table.md')
    env = dict(os.environ, CAPSTONE_HDD=hdd)
    p = subprocess.run([sys.executable, '-I', GEN, '--sessions', sessions, '--out', out], env=env, capture_output=True, text=True)
    js = json.load(open(os.path.join(OUT, tag, 'table.json'))) if p.returncode in (0, 1) else None
    return p.returncode, p.stdout + p.stderr, js, (open(out).read() if js else '')


def main_row(md, stage):
    for l in md.splitlines():
        if l.startswith(f'| {stage} '): return [c.strip() for c in l.strip('|').split('|')]
    return None


# ---------------------------------------------------------------- positive control on the real captures
refs = json.load(open(os.path.join(FT, 'references.json')))
rc, log, js, md = gen(HDD, os.path.join(FT, 'sessions.json'), 'real')
check('real-run', rc == 0 and js is not None, f'gen-table rc={rc}: {log.strip().splitlines()[0] if log.strip() else ""}')
if js:
    S = refs['controls']['session']
    got = {(u['boot'], u['stage']): u for u in js['used'] if u['session'] == S}
    bad, n = [], 0
    for boot, exp in refs['controls']['boots'].items():
        for st, t in exp.items():
            if st == 'sha16': continue
            u = got.get((boot, st)); n += 1
            if not u or abs(u['time'] - t) > 0.005 or u['sha16'] != exp['sha16']:
                bad.append(f'{boot} {st}: want {t} {exp["sha16"]}, got {u and (u["time"], u["sha16"])}')
    check('positive-gbF-12-boots', not bad and n == 18, f'{n - len(bad)}/{n} stage readings equal the gapbatch RESULTS table (time and uart sha16)' + ('; ' + '; '.join(bad) if bad else ''))
    lead = [('01-CF-B5TL1-g4mk', 'perl_makerand', 263.83), ('05-CF-B5TL1-g4mk', 'perl_makerand', 263.71),
            ('09-CF-B5TL1-g1b', 'lbm', 998.19), ('09-CF-B5TL1-g1b', 'nab', 720.02), ('09-CF-B5TL1-g1b', 'xz', 4594.49),
            ('09-CF-B5TL1-g1b', 'mcf', 6261.89), ('11-CF-gtr', 'gcc_train01', 1887.02), ('12-CF-AGP-gtr', 'gcc_train01', 1877.34)]
    for boot, st, t in lead:
        u = got.get((boot, st))
        check(f'positive-lead {boot} {st}', bool(u) and abs(u['time'] - t) < 0.005,
              f'want {t}, generator reads {u["time"] if u else None} (variant {u["variant"] if u else "-"}, uart {u["sha16"] if u else "-"})')
    ref_an = [a for a in js['anomalies'] if a.startswith('reference ')]
    check('positive-reference-resum', not ref_an, 'every campaign constituent set re-sums to its copied mean (incl. the full test as makerand + test.pl)'
          + ('; ' + '; '.join(ref_an) if ref_an else '') + f"; acknowledged: {[n for n in js['notes'] if 'acknowledged' in n]}")

# ---------------------------------------------------------------- mirror for the fabricated sessions
if os.path.basename(MIR) == 'mirror' and os.path.dirname(MIR) == HERE and os.path.isdir(MIR):
    shutil.rmtree(MIR)
MB = os.path.join(MIR, 'b5b2linux'); os.makedirs(MB)
for n in os.listdir(REAL): os.symlink(os.path.join(REAL, n), os.path.join(MB, n))

import hashlib
def sha16(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]


def fake_boot(session, nn, img, block, verdict, ctl, runs, read=None, uart=None, grade_text=None):
    stem = os.path.join(MB, f'{session}-{nn}-{img}')
    os.makedirs(stem, exist_ok=True)
    if uart: shutil.copyfile(uart, stem + '/uart.txt')
    else: open(stem + '/uart.txt', 'w').write(f'fabricated control capture {session} {nn} {img}\nTRAPTEST: done\n')
    if grade_text is None:
        bench = block.split('-', 1)[1]
        rl = read or f'    READ {bench} test capstone-lifetimes: 1/1 commands ended, rc!=0: 0, hashes 5, in-band 2, specdiff 1/1 PASS'
        g = ['capture: 100 chars; OpenSBI banner present; Run /init present', 'C AS PREDICTED: okTRAPTEST: control smoke.dom rc=7',
             f'S {block} {verdict}: QSTEP rc=0; read rc=0', rl]
        g += [f'    run{i}: rc 0 {t} s instret None cycles None (bench line NOT fresh)' for i, t in enumerate(runs)]
        g += [f'  TRAPTEST: stage {block} rc=0', '', f'B5B2-SPECCHAIN C={ctl} {block}={verdict} done=yes']
        grade_text = '\n'.join(g) + '\n'
    open(stem + '.grade.txt', 'w').write(grade_text)
    with open(os.path.join(MB, session + '.orch.txt'), 'a') as o:
        o.write(f'2099-01-01T00:00:00Z {nn} {img}: READ: RUN END rc=0, TRAPTEST: done seen, grade done=yes; '
                f'capture <ctl>/uart.txt (sha16 {sha16(stem + "/uart.txt")}); B5B2-SPECCHAIN C={ctl}\n')
    return stem


cfg = json.load(open(os.path.join(FT, 'sessions.json')))
# The fabricated nb controls need an nb track with no real data in it: drop every real nb session from the control
# config, so a live nb boot cannot fill the cells the negative controls expect to stay empty.
real_nb = [k for k, v in cfg['sessions'].items() if v.get('track') == 'nb']
cfg['sessions'] = {k: v for k, v in cfg['sessions'].items() if k not in real_nb}
cfg['ignore_sessions'] = list(cfg.get('ignore_sessions', [])) + real_nb
FULL, PLAIN, FTS, ZERO, MISS = 'ctlF-b0-20990101T0000', 'ctlP-b0-20990101T0000', 'ctlFT-b0-20990101T0000', 'ctlZ-b0-20990101T0000', 'ctlM-b0-20990101T0000'
cfg['sessions'][FULL] = {'arm': 'Full', 'seal': 'fabricated', 'track': 'nb'}
cfg['sessions'][PLAIN] = {'arm': 'Plain', 'seal': 'fabricated', 'track': 'nb'}
ses = os.path.join(OUT, 'sessions-ctl.json'); os.makedirs(OUT, exist_ok=True); json.dump(cfg, open(ses, 'w'), indent=1)

# A: C=ok, PASS, no nb Plain files
fake_boot(FULL, '01', 'CF-AGP-g4mk', 'B5TL1-500.perlbench_r', 'PASS', 'ok', ['300.0'])
rc, log, js, md = gen(MIR, ses, 'A')
u = [x for x in js['used'] if x['session'] == FULL]
check('A-counted', len(u) == 1 and u[0]['time'] == 300.0 and u[0]['variant'] == 'b', f'fabricated C=ok PASS boot used: {[(x["boot"], x["stage"], x["time"], x["variant"]) for x in u]}')
row = main_row(md, 'perlbench makerand (not in the geomean)')
check('A-missing-plain-dash', row is not None and row[7] == '—' and js['cells']['nb|Full|perl_makerand'] is None,
      f'nb F/P makerand cell = {row[7] if row else None!r} with nb Full N=1 and the nb Plain session absent')
check('A-missing-session-noted', any(PLAIN in n and 'no image dir or grade file' in n for n in js['notes']),
      f'note: {[n for n in js["notes"] if PLAIN in n]}')
nbcells = [row[7], row[8]] if row else []
check('A-no-zero', all(c == '—' for c in nbcells) and not any(c.startswith('0') for c in (row or [])), f'nb cells {nbcells}')

# B: the same file with C=FAILED
g = os.path.join(MB, f'{FULL}-01-CF-AGP-g4mk.grade.txt'); t = open(g).read()
open(g, 'w').write(t.replace('B5B2-SPECCHAIN C=ok', 'B5B2-SPECCHAIN C=FAILED'))
rc, log, js, md = gen(MIR, ses, 'B')
u = [x for x in js['used'] if x['session'] == FULL]
e = [x for x in js['excluded'] if x['session'] == FULL]
check('B-failed-excluded', not u and len(e) == 1 and 'C=FAILED' in e[0]['reason'], f'used {len(u)}, excluded {[(x["boot"], x["reason"]) for x in e]}')
row = main_row(md, 'perlbench makerand (not in the geomean)')
check('B-dash', row is not None and row[7] == '—' and '| perlbench makerand | Full |' not in md.split('## Detail: nb')[1].split('##')[0],
      f'nb F/P makerand cell = {row[7] if row else None!r}; nb detail has no Full makerand row')
open(g, 'w').write(t)   # back to C=ok

# C: the nb Plain session appears -> the cell fills (the '—' above was the missing data, not a dead column)
fake_boot(PLAIN, '01', 'PLM-g4mk', 'PLM-500.perlbench_r', 'PASS', 'ok', ['250.0'])
rc, log, js, md = gen(MIR, ses, 'C')
row = main_row(md, 'perlbench makerand (not in the geomean)')
check('C-cell-fills', row is not None and row[7] == '1.200 (b; N=1/1)', f'nb F/P makerand cell = {row[7] if row else None!r} (300/250)')

# D: the full-test exception, on a copy of ftCF3's real capture
src = os.path.join(REAL, 'ftCF3-b2-20261202T1553-01-CF-ft-r3')
cfg['sessions'][FTS] = {'arm': 'Full', 'seal': 'fabricated', 'track': 'nb'}; json.dump(cfg, open(ses, 'w'), indent=1)
stem = fake_boot(FTS, '01', 'CF-ft', None, None, None, None, uart=src + '/uart.txt', grade_text=open(src + '.grade.txt').read())
shutil.copyfile(src + '.results-ft.txt', stem + '.results-ft.txt')
rc, log, js, md = gen(MIR, ses, 'D1')
u = [x for x in js['used'] if x['session'] == FTS]
check('D-ft-miss-accepted', len(u) == 1 and u[0]['stage'] == 'perl_fulltest' and abs(u[0]['time'] - 13690.54) < 0.005 and 'FT-READ-GATE PASS' in u[0]['how'],
      f'{[(x["stage"], x["time"], x["how"]) for x in u]}')
open(stem + '.ft-read-gate.txt', 'w').write('FAIL test.out d9e88cdc\nFT-READ-GATE FAIL: test.out d9e88cdc\n')
rc, log, js, md = gen(MIR, ses, 'D2')
u = [x for x in js['used'] if x['session'] == FTS]; e = [x for x in js['excluded'] if x['session'] == FTS]
check('D-ft-gate-fail-excluded', not u and len(e) == 1 and 'FT-READ-GATE FAIL' in e[0]['reason'], f'{[(x["stage"], x["reason"][:110]) for x in e]}')

# E: a PASS block with no runK line
cfg['sessions'][ZERO] = {'arm': 'Full', 'seal': 'fabricated', 'track': 'nb'}; json.dump(cfg, open(ses, 'w'), indent=1)
fake_boot(ZERO, '01', 'CF-AGP-g2i', 'B5TL1-538.imagick_r', 'PASS', 'ok', [])
rc, log, js, md = gen(MIR, ses, 'E')
check('E-zero-runs-is-error', rc == 1 and any(ZERO in a and 'no runK' in a for a in js['anomalies'])
      and not [x for x in js['used'] if x['session'] == ZERO], f'gen rc={rc}; anomalies {[a for a in js["anomalies"] if ZERO in a]}')
del cfg['sessions'][ZERO]

# F: a MISS on a stage that has no exception
cfg['sessions'][MISS] = {'arm': 'Full', 'seal': 'fabricated', 'track': 'nb'}; json.dump(cfg, open(ses, 'w'), indent=1)
fake_boot(MISS, '01', 'CF-AGP-gtr', 'B5TL1-502.gcc_r', 'MISS', 'ok', ['1900.0'],
          read='    READ 502.gcc_r train capstone-lifetimes: 1/1 commands ended, rc!=0: 0, hashes 5, in-band 3, specdiff 0/1 PASS')
rc, log, js, md = gen(MIR, ses, 'F')
e = [x for x in js['excluded'] if x['session'] == MISS]
check('F-miss-excluded', not [x for x in js['used'] if x['session'] == MISS] and len(e) == 1 and 'MISS' in e[0]['reason'],
      f'{[(x["stage"], x["reason"]) for x in e]}')

# G: a grade file in a session that looks like ours but is not configured is reported, not silently skipped
fake_boot('nbG-b0-20990101T0000', '01', 'CF-AGP-g2i', 'B5TL1-538.imagick_r', 'PASS', 'ok', ['11.0'])
rc, log, js, md = gen(MIR, ses, 'G')
check('G-unconfigured-reported', any('UNCONFIGURED' in n and 'nbG-b0-20990101T0000' in n for n in js['notes'])
      and not [x for x in js['used'] if x['session'] == 'nbG-b0-20990101T0000'], f"{[n for n in js['notes'] if 'nbG' in n]}")

final = f'CONTROLS: {"ALL PASS" if not fails else "FAILED: " + ", ".join(fails)}'
print(final)
import datetime
open(os.path.join(OUT, 'controls.log'), 'w').write(f'run {datetime.datetime.now(datetime.timezone.utc):%Y-%m-%dT%H:%M:%SZ}\n' + '\n'.join(LOGLINES + [final]) + '\n')
sys.exit(1 if fails else 0)
