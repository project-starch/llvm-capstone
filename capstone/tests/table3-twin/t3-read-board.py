#!/usr/bin/env python3
"""t3-read-board.py READER [--icount-shift S] [--fw-fixed F] [--k-entry K] CAPTURE:TWINCAPTURE ... (nested lane, 2026-12-01):
Table 3's readings from board captures, each graded against the twin capture of the same overlay.

It is t3-read.py's arithmetic (the same window, cycles outside the kernel = cycle - Kcycle, program instructions by the
same formula), with what a board capture needs:
- **Splices.** Before any line is matched, every foreign fragment is cut out of the whole capture with read-ticklog.py's
  own two rules (a kernel "[ t]" line through its newline; a "TRAPTEST: tick t" line), whole or spliced mid-line. The
  table itself is decoded by read-ticklog.py's table() from the raw capture, as that reader does.
- **No silent loss.** Every stage's command count comes from its @@SPEC-STAGE line (commands=N); a stage with fewer
  @@SPEC-END lines, or a capture with no stage, exits 2.
- **Outputs.** Per command, the board's output check against the twin's same command: the @@B5-ORACLE lines for SQLite
  (its st.out carries timings), the @@B5-OUT sha256 for every other stage, plus the @@B5-CHECK lines where the stage
  prints them. OUTPUT ... SAME or DIFFERS.
- **Status.** A command FAILED when its rc differs from the twin's same command (v2, 2026-12-01: the FFmpeg driver's
  success status is 5, FFAPP_M5_ALL, so "rc != 0" read every twin-f3 command as failed; the board lane found it).
- **A full table.** The log records 2^20 interrupts and counts the rest as lost. A command whose window ends after the
  last recorded interrupt is TRUNCATED: its run time is read, its cycles are not.
- **Pairs across boots.** Stages named <x>-a and <x>-b (php, cpython) are one pair, u1 p1 from -a and p2 u2 from -b.
No key-match: the board has no opcount. The board's unit is 1 (no -icount); the twin's is --icount-shift 7.
Exit 0 with every command read and every output SAME; 1 if any output DIFFERS, a command failed or was TRUNCATED; 2 if
the capture cannot be read."""
import re, sys, types


def opt(a, name, default, kind=float):
    if name in a:
        i = a.index(name); v = kind(a[i + 1]); del a[i:i + 2]; return v
    return default


a = sys.argv[1:]
SH = opt(a, '--icount-shift', 0, int); FWF = opt(a, '--fw-fixed', 251.0); KE = opt(a, '--k-entry', 170.0)
TSH = opt(a, '--twin-icount-shift', 7, int)
if len(a) < 2:
    sys.exit(__doc__)
src = open(a[0]).read()
if not src.rstrip().endswith('\nmain()'):
    sys.exit(f'{a[0]}: does not end in a bare main() call')
R = types.ModuleType('rd'); exec(compile(src.rstrip()[:-len('main()')], a[0], 'exec'), R.__dict__)

FOREIGN = (re.compile(r'\[\s*\d+\.\d+\][^\n]*\n?'), re.compile(r'TRAPTEST: tick [0-9.]+\n?'))


def clean(log):
    for p in FOREIGN:
        log = p.sub('', log)
    return log


def stages(log):
    """{stage: dict(n=declared commands, cmds={arm: (i, rc, up0, up1)}, out={arm: [check lines]})} in order."""
    st, cur = {}, None
    for ln in log.split('\n'):
        m = re.search(r'@@SPEC-STAGE (\S+) arms=\S+ commands=(\d+)', ln)
        if m:
            cur = m.group(1); st[cur] = dict(n=int(m.group(2)), cmds={}, out={}); continue
        if cur is None:
            continue
        m = re.search(r'@@SPEC-END (\d+) run (\S+) 0 rc=(\d+) up0=([0-9.]+) up1=([0-9.]+)', ln)
        if m:
            st[cur]['cmds'][m.group(2)] = (int(m.group(1)), int(m.group(3)), float(m.group(4)), float(m.group(5)))
            continue
        m = re.search(r'@@B5-(ORACLE|OUT|CHECK) (u1|u2|p1|p2) (.*)', ln)
        if m:
            st[cur]['out'].setdefault(m.group(2), []).append(f'{m.group(1)} {m.group(3).rstrip()}')
    return st


def graded(stage, lines):
    """the lines an output is graded on: SQLite's oracle lines (its st.out has timings), else OUT + CHECK lines"""
    if stage == 't3-sqlite':
        return [l for l in lines if l.startswith('ORACLE ')]
    return [l for l in lines if l.startswith(('OUT ', 'CHECK '))]


bad, rows = 0, []
for pair in a[1:]:
    cap, twin = pair.split(':')
    raw = open(cap, 'rb').read().decode(errors='replace').replace('\r', '')
    traw = open(twin, 'rb').read().decode(errors='replace').replace('\r', '')
    log, tlog = clean(raw), clean(traw)
    hd, recs, sha = R.table(raw)
    U = 1 << SH
    f = (hd['cf'] - hd['c0']) / ((hd['tf'] - hd['t0']) / 1e9)
    times, c = [hd['t0'] / 1e9], 0
    for dc, *_ in recs:
        c += dc; times.append(hd['t0'] / 1e9 + c / f)
    prog = lambda r: (r[1] - r[4] - r[8] - r[10]) / U - FWF * r[7] - KE * r[6]
    print(f'CAPTURE {cap} TABLE sha256 {sha} n={hd["n"]} lost={hd["lost"]} fw_ok={hd["fw_ok"]} f={f:,.0f} '
          f'last-interrupt {times[-1]:.2f} s')
    S, T = stages(log), stages(tlog)
    if not S:
        print(f'ERROR {cap}: no @@SPEC-STAGE line'); sys.exit(2)
    for st, d in S.items():
        if len(d['cmds']) != d['n']:
            print(f'ERROR {cap} {st}: {len(d["cmds"])} @@SPEC-END lines, {d["n"]} declared'); sys.exit(2)
        if st not in T or len(T[st]['cmds']) != d['n']:
            print(f'ERROR {twin}: no complete {st} to grade against'); sys.exit(2)
        for arm, (i, rc, u0, u1) in sorted(d['cmds'].items(), key=lambda x: x[1][0]):
            mine, ref = graded(st, d['out'].get(arm, [])), graded(st, T[st]['out'].get(arm, []))
            same = bool(ref) and mine == ref
            print(f'OUTPUT {st} {arm} {"SAME" if same else "DIFFERS"} as the twin ({len(mine)} graded lines)')
            if not same:
                bad = 1
                for l in sorted(set(mine) ^ set(ref))[:12]:
                    print(f'  {"board" if l in mine else "twin "}: {l}')
            tw = T[st]['cmds'][arm]
            if rc != tw[1]:
                print(f'FAILED {st} {arm} rc={rc}, the twin\'s rc={tw[1]}'); bad = 1
            ratio = (u1 - u0) / (tw[3] - tw[2])
            if u1 > times[-1]:
                print(f'CMD {st} {arm} rc={rc} run {u1 - u0:.2f} s (board/twin {ratio:.3f}) TRUNCATED: the table ends at '
                      f'{times[-1]:.2f} s, before up1'); bad = 1
                rows.append(dict(stage=st, name=arm, run=u1 - u0, pcyc=None, prog=None)); continue
            W = R.window(times, u0, u1)
            if len(W) < 2:
                print(f'ERROR {st} {arm}: {len(W)} interrupts in [{u0}, {u1}]'); sys.exit(2)
            wr = recs[W[0]:W[-1]]
            r = dict(stage=st, name=arm, run=u1 - u0, cyc=sum(x[0] for x in wr) / U,
                     pcyc=sum(x[0] - x[3] for x in wr) / U, prog=sum(prog(x) for x in wr), ticks=len(wr))
            rows.append(r)
            print(f'CMD {st} {arm} rc={rc} run {r["run"]:.2f} s (board/twin {ratio:.3f}) ticks {r["ticks"]} cycles '
                  f'{r["cyc"]:,.0f} outside-kernel {r["pcyc"]:,.0f} program {r["prog"]:,.0f}')
base = lambda s: re.sub(r'-[ab]$', '', s)
for st in dict.fromkeys(base(r['stage']) for r in rows):
    P = {r['name']: r for r in rows if base(r['stage']) == st}
    if sorted(P) != ['p1', 'p2', 'u1', 'u2']:
        print(f'PAIR {st}: incomplete ({sorted(P)})'); bad = 1; continue
    for q, lab in (('run', 'run time'), ('pcyc', 'cycles outside the kernel'), ('prog', 'program instructions')):
        if any(P[k][q] is None for k in P):
            print(f'PAIR {st} {lab}: not read (a TRUNCATED window)'); continue
        u = (P['u1'][q] + P['u2'][q]) / 2; p = (P['p1'][q] + P['p2'][q]) / 2
        su = abs(P['u1'][q] - P['u2'][q]) / u; sp = abs(P['p1'][q] - P['p2'][q]) / p
        print(f'PAIR {st} {lab}: stock {u:,.2f} protected {p:,.2f} change {100 * (p / u - 1):+.3f} % '
              f'(repeat spread stock {100 * su:.3f} %, protected {100 * sp:.3f} %)')
print('END bad' if bad else 'END ok')
sys.exit(bad)
