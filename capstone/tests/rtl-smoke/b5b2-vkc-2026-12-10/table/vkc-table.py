#!/usr/bin/env python3
"""gen-table.py: the Line B final results table, regenerated from the board captures' grade files.

Reads   $CAPSTONE_HDD/b5b2linux/<session>-NN-<image>.grade.txt for every session in sessions.json,
        references.json (the campaign's copied means, the paper's constants, the positive-control oracle).
Writes  table.md (default: beside this script), and a uart sha16 cache beside it.

Rules (each one is checked, and a boot or block that fails one is listed with its reason, never dropped silently):
- A boot counts only if its grade's LAST 'B5B2-SPECCHAIN' line has C=ok and done=yes, and, when the session has an
  orch.txt, the orchestrator's last status line for that boot is READ (with the same uart sha16 if it names one).
- A block counts only if that line says <block>=PASS. One exception: the Capstone perl full test, which counts on MISS
  when its READ line says 'specdiff 1/2' AND its read gate PASSes (<stem>.ft-read-gate.txt, or the board lane's
  ft-read-gate.py run here on <stem>.results-ft.txt).
- The row comes from the IMAGE name (an allowlist); the block must be the bench that image runs. perlbench makerand is
  the 1-command block of a g4mk image, the full test the 2-command block of an ft image (makerand + test.pl).
- A stage's time is the SUM of its block's runK lines, every one rc 0. A PASS block with no runK line is an ERROR.
- Variant (a) = the campaign's B5TL1 build, (b) = the auipcgp build (AGP in the image name). They are never pooled.
- Ratios are ratios of means. Missing data prints '—', never 0. A geomean needs all 8 paper stages.
Exit status: 0 table written, no anomaly; 1 table written, but an ERROR anomaly is listed in it; 2 no table (bad input).
Paths in the output are relative to $CAPSTONE_HDD.
"""
import argparse, datetime, getpass, hashlib, json, math, os, re, subprocess, sys

HDD = os.environ.get('CAPSTONE_HDD') or f'/mnt/hdd/{getpass.getuser()}/capstone'   # unset: this account's capstone root
HERE = os.path.dirname(os.path.abspath(__file__))
FT_GATE_SHA16 = '0886435ece7b5c44'   # the ft-read-gate.py orch-nb.sh pins

STAGES = [('gcc_train01', 'gcc train01'), ('imagick', 'imagick'), ('perl_fulltest', 'perlbench full test'),
          ('perl_makerand', 'perlbench makerand'), ('lbm', 'lbm'), ('nab', 'nab'), ('xz', 'xz'), ('mcf', 'mcf'),
          ('x264', 'x264')]
SNAME = dict(STAGES)
PAPER8 = ['gcc_train01', 'imagick', 'perl_fulltest', 'lbm', 'nab', 'xz', 'mcf', 'x264']
ARMS = ['Full', '+Spatial', 'Plain']
ARM_PREFIX = {'Full': 'CF', '+Spatial': 'CS', 'Plain': 'PLM'}
BENCH = {'gcc_train01': '502.gcc_r', 'imagick': '538.imagick_r', 'perl_fulltest': '500.perlbench_r',
         'perl_makerand': '500.perlbench_r', 'lbm': '519.lbm_r', 'nab': '544.nab_r', 'xz': '557.xz_r',
         'mcf': '505.mcf_r', 'x264': '525.x264_r'}
IMG_RE = re.compile(r'^(CF|CS|PLM)(?:-(B5TL1|AGP|SC-LPF|SC))?-(g4mk|g2i|gtr|g1b|ft|x264w|x264b)$')
GROUP = {'g4mk': ['perl_makerand'], 'ft': ['perl_fulltest'], 'g2i': ['imagick'], 'gtr': ['gcc_train01'],
         'g1b': ['lbm', 'nab', 'xz', 'mcf'], 'x264w': ['x264'], 'x264b': ['x264']}
# (input set, number of commands) a block must declare on its READ line; None = not checked
EXPECT = {'perl_makerand': ('test', 1), 'perl_fulltest': ('test', 2), 'gcc_train01': ('train', None),
          'imagick': ('test', None), 'lbm': ('test', None), 'nab': ('test', None), 'xz': ('test', None),
          'mcf': ('test', None), 'x264': ('test', None)}
GRADE_RE = re.compile(r'^(?P<session>.+)-(?P<nn>\d\d)-(?P<image>[A-Za-z0-9][A-Za-z0-9-]*)\.grade\.txt$')


def die(msg):
    print(f'gen-table: NO TABLE: {msg}', file=sys.stderr)
    sys.exit(2)


def rel(p):
    a = os.path.abspath(p)
    h = os.path.abspath(HDD) + os.sep
    return '$CAPSTONE_HDD/' + a[len(h):] if a.startswith(h) else a


class Sha16:
    """sha256(uart.txt)[:16], cached by (size, mtime_ns) so a rerun hashes only new or changed captures."""
    def __init__(self, path, use):
        self.path, self.use, self.c, self.dirty = path, use, {}, False
        if use and os.path.exists(path):
            try: self.c = json.load(open(path))
            except Exception: self.c = {}

    def __call__(self, f):
        if not os.path.isfile(f):
            return None
        st = os.stat(f); k = rel(f); e = self.c.get(k)
        if e and e[0] == st.st_size and e[1] == st.st_mtime_ns:
            return e[2]
        h = hashlib.sha256()
        with open(f, 'rb') as fh:
            for b in iter(lambda: fh.read(1 << 20), b''): h.update(b)
        v = h.hexdigest()[:16]; self.c[k] = [st.st_size, st.st_mtime_ns, v]; self.dirty = True
        return v

    def save(self):
        if self.use and self.dirty:
            tmp = self.path + '.tmp'; json.dump(self.c, open(tmp, 'w'), indent=0, sort_keys=True); os.replace(tmp, self.path)


def parse_grade(path):
    """-> dict(last=<last SPECCHAIN line or None>, tokens={k: v}, blocks={name: {...}})"""
    L = open(path, errors='replace').read().splitlines()
    last = None
    for l in L:
        if l.startswith('B5B2-SPECCHAIN'): last = l
    tok = {}
    if last:
        for t in last.split()[1:]:
            if '=' in t: k, v = t.split('=', 1); tok[k] = v
    blocks, cur = {}, None
    for l in L:
        m = re.match(r'^S (\S+) (\S+?):', l)
        if m:
            cur = {'name': m.group(1), 's_verdict': m.group(2), 'read': None, 'runs': []}
            blocks[cur['name']] = cur; continue
        if cur is None: continue
        if not l.startswith('    '):
            cur = None; continue
        m = re.match(r'^\s+READ (\S+) (\S+) \S+: (\d+)/(\d+) commands ended.*specdiff (\d+)/(\d+)', l)
        if m:
            cur['read'] = {'bench': m.group(1), 'input': m.group(2), 'ended': int(m.group(3)), 'cmds': int(m.group(4)),
                           'sd_pass': int(m.group(5)), 'sd_n': int(m.group(6))}
            continue
        m = re.match(r'^\s+run(\d+): rc (-?\d+) ([0-9.]+) s\b', l)
        if m: cur['runs'].append((int(m.group(1)), int(m.group(2)), float(m.group(3))))
    return {'last': last, 'tok': tok, 'blocks': blocks}


def parse_orch(path):
    """-> {(nn, image): (status, sha16 or None, line)} from the orchestrator's LAST status line per boot."""
    st = {}
    if not os.path.isfile(path): return None
    for l in open(path, errors='replace'):
        m = re.match(r'^\S+ (\d\d) (\S+): (READ|NO READING|VOID)\b(.*)', l)
        if not m: continue
        sha = re.search(r'sha16 ([0-9a-f]{16})', m.group(4))
        st[(m.group(1), m.group(2))] = (m.group(3), sha.group(1) if sha else None, l.strip()[:200])
    return st


def ft_gate(stem):
    """-> (ok, how). The read gate of a Capstone perl full test MISS."""
    g = stem + '.ft-read-gate.txt'
    if os.path.isfile(g):
        lines = [l.strip() for l in open(g, errors='replace') if l.strip()]
        last = lines[-1] if lines else ''
        return last == 'FT-READ-GATE PASS', f'{os.path.basename(g)}: {last or "(empty)"}'
    r = stem + '.results-ft.txt'
    gate = os.path.join(HDD, 'b5b2linux', 'ft-read-gate.py')
    if not os.path.isfile(r):
        return False, 'no .ft-read-gate.txt and no .results-ft.txt'
    if not os.path.isfile(gate):
        return False, f'{rel(gate)} missing'
    gs = hashlib.sha256(open(gate, 'rb').read()).hexdigest()[:16]
    if gs != FT_GATE_SHA16:
        return False, f'ft-read-gate.py is {gs}, not the pinned {FT_GATE_SHA16}'
    p = subprocess.run([sys.executable, '-I', gate, r], capture_output=True, text=True, timeout=60)
    last = (p.stdout.strip().splitlines() or [''])[-1]
    return p.returncode == 0 and last == 'FT-READ-GATE PASS', f'ft-read-gate.py {gs} on {os.path.basename(r)}: rc={p.returncode} {last}'


def collect(cfg, sha):
    D = os.path.join(HDD, 'b5b2linux')
    if not os.path.isdir(D): die(f'{rel(D)} is not a directory (CAPSTONE_HDD={HDD!r})')
    names = os.listdir(D); D0, names0 = D, names
    used, excluded, pending, anomalies, notes = [], [], [], [], []
    by_session = {}
    for n in names:
        m = GRADE_RE.match(n)
        if m: by_session.setdefault(m.group('session'), []).append(m)
    # sessions whose name looks like ours but are not configured
    for s in sorted(by_session):
        if s in cfg['sessions'] or s in cfg.get('ignore_sessions', []): continue
        if any(s.startswith(p) for p in cfg.get('watch_prefixes', [])):
            notes.append(f'UNCONFIGURED session `{s}` has {len(by_session[s])} grade file(s); add it to sessions.json or ignore_sessions')
    for s, sc in cfg['sessions'].items():
        arm, track = sc['arm'], sc['track']
        D = os.path.join(HDD, sc['dir']) if sc.get('dir') else D0
        names = os.listdir(D) if sc.get('dir') else names0
        if arm not in ARMS or track not in cfg['tracks']: die(f'sessions.json: {s}: bad arm {arm!r} or track {track!r}')
        # exact session name, then -NN-<image>.grade.txt (no prefix glob: gbF-b1-...T1427 never matches gbF-b1-...T1628)
        grades = sorted((m for m in (re.match(r'^(?P<nn>\d\d)-(?P<image>[A-Za-z0-9][A-Za-z0-9-]*)\.grade\.txt$', n[len(s) + 1:])
                                     for n in names if n.startswith(s + '-')) if m), key=lambda m: m.group('nn'))
        imgdirs = sorted(n for n in names if n.startswith(s + '-') and re.match(r'^\d\d-[^.]+$', n[len(s) + 1:])
                         and os.path.isdir(os.path.join(D, n)))
        orch = parse_orch(os.path.join(D, s + '.orch.txt'))
        if not grades and not imgdirs:
            notes.append(f'session `{s}` ({arm}, {track}): configured, no image dir or grade file yet'); continue
        graded = {m.group('nn') + '-' + m.group('image') for m in grades}
        for d in imgdirs:
            if d[len(s) + 1:] not in graded:
                pending.append((s, d[len(s) + 1:], 'image dir present, no grade file yet (running, or not graded)'))
        for m in grades:
            nn, img = m.group('nn'), m.group('image'); stem = os.path.join(D, f'{s}-{nn}-{img}')
            boot = f'{nn}-{img}'
            def ex(reason, stage='*', err=False):
                excluded.append((s, boot, stage, reason))
                if err: anomalies.append(f'{s} {boot} {stage}: {reason}')
            im = IMG_RE.match(img)
            if not im:
                ex('image not in the table allowlist (not a table stage image)'); continue
            pre, var, grp = im.group(1), im.group(2), im.group(3)
            if pre != ARM_PREFIX[arm]:
                ex(f'image prefix {pre} does not match the session arm {arm}', err=True); continue
            if grp == 'x264b' and pre != 'PLM':
                ex('Capstone x264b writes the malformed stream; only x264w counts'); continue
            variant = '-' if arm == 'Plain' else ('b' if var == 'AGP' else 'c' if var == 'SC-LPF' else 'a')
            g = parse_grade(stem + '.grade.txt')
            if not g['last']:
                ex('no B5B2-SPECCHAIN line'); continue
            if g['tok'].get('C') != 'ok':
                ex(f"control C={g['tok'].get('C')} (not ok)"); continue
            if g['tok'].get('done') != 'yes':
                ex(f"done={g['tok'].get('done')} (not yes)"); continue
            u = sha(stem + '/uart.txt')
            if u is None:
                ex('no uart.txt in the image dir', err=True); continue
            if orch is None:
                ex('session has no orch.txt: the read gate cannot be checked'); continue
            os_ = orch.get((nn, img))
            if os_ is None:
                ex('no READ / NO READING line for this boot in orch.txt (not yet read)'); continue
            if os_[0] != 'READ':
                ex(f'orch: {os_[0]} ({os_[2][:120]})'); continue
            if os_[1] and os_[1] != u:
                ex(f'uart sha16 {u} differs from the orch READ line {os_[1]}', err=True); continue
            for stage in GROUP[grp]:
                bname = next((b for b in g['blocks'] if b.endswith('-' + BENCH[stage])), None)
                if bname is None:
                    ex(f'no block for {BENCH[stage]}', stage, err=True); continue
                b = g['blocks'][bname]
                v = g['tok'].get(bname)
                if v is None:
                    ex(f'{bname} absent from the SPECCHAIN line', stage, err=True); continue
                if v != b['s_verdict']:
                    ex(f'SPECCHAIN {v} != block line {b["s_verdict"]}', stage, err=True); continue
                rd = b['read']
                if rd is None:
                    ex('block has no READ line', stage, err=True); continue
                want_in, want_n = EXPECT[stage]
                if rd['input'] != want_in or (want_n is not None and rd['cmds'] != want_n) or rd['ended'] != rd['cmds']:
                    ex(f"READ says {rd['input']} {rd['ended']}/{rd['cmds']} commands; {SNAME[stage]} wants {want_in}"
                       f"{'' if want_n is None else f' {want_n}/{want_n}'}", stage, err=True); continue
                how = 'PASS'
                if v != 'PASS':
                    if stage == 'perl_fulltest' and arm != 'Plain' and v == 'MISS' and (rd['sd_pass'], rd['sd_n']) == (1, 2):
                        ok, why = ft_gate(stem)
                        if not ok:
                            ex(f'MISS, and the full-test read gate does not PASS ({why})', stage); continue
                        how = f'MISS + specdiff 1/2 + {why}'
                    else:
                        ex(f'{bname}={v}', stage); continue
                runs = b['runs']
                if not runs:
                    ex('PASS block with no runK line', stage, err=True); continue
                if any(rc != 0 for _, rc, _ in runs):
                    ex(f'a runK line has rc != 0: {runs}', stage, err=True); continue
                t = round(sum(x for _, _, x in runs), 2)
                used.append({'track': track, 'session': s, 'arm': arm, 'seal': sc.get('seal', ''), 'boot': boot,
                             'variant': variant, 'stage': stage, 'time': t, 'nruns': len(runs), 'sha16': u,
                             'uart': rel(stem + '/uart.txt'), 'how': how})
    return used, excluded, pending, anomalies, notes


def check_references(refs, sha):
    """Hash each reference constituent's uart and re-sum its block; -> (rows, anomalies)."""
    D = os.path.join(HDD, 'b5b2linux'); rows, an, notes = [], [], []
    for arm in ARMS:
        for stage, _ in STAGES:
            r = refs['campaign']['means'].get(arm, {}).get(stage)
            if not r: continue
            sums = []
            for c in r.get('constituents', []):
                stem = os.path.join(D, c); u = sha(stem + '/uart.txt')
                pfx = r.get('uart_prefix', {}).get(c)
                t, verdict = None, 'no grade file'
                if os.path.isfile(stem + '.grade.txt'):
                    g = parse_grade(stem + '.grade.txt')
                    bn = next((b for b in g['blocks'] if b.endswith('-' + BENCH[stage])), None)
                    if bn:
                        verdict = g['tok'].get(bn, '?'); runs = g['blocks'][bn]['runs']
                        t = round(sum(x for _, _, x in runs), 2) if runs else None
                if u is None: an.append(f'reference {arm} {stage}: {c} has no uart.txt')
                if pfx and (u is None or not u.startswith(pfx)):
                    an.append(f'reference {arm} {stage}: {c} uart {u} does not start with the cited prefix {pfx}')
                if t is None: an.append(f'reference {arm} {stage}: {c} has no timed block for {BENCH[stage]}')
                else: sums.append(t)
                rows.append((arm, stage, r['mean'], c, t, verdict, u, pfx))
            if sums and len(sums) == len(r.get('constituents', [])):
                m = sum(sums) / len(sums); tol = 0.0051 if r['mean'] >= 100 else 0.00051
                ack = r.get('resum_ack')
                if ack is not None and abs(m - ack['resum']) < 1e-4 and len(sums) == r['n']:
                    notes.append(f'reference {arm} {stage}: constituents re-sum to {m:.4f}, the copied mean is {r["mean"]}: '
                                 f'acknowledged in references.json ({ack["why"]})')
                elif abs(m - r['mean']) > tol or len(sums) != r['n']:
                    an.append(f'reference {arm} {stage}: constituents re-sum to {m:.4f} (N={len(sums)}), '
                              f'the copied mean is {r["mean"]} (N={r["n"]})')
    return rows, an, notes


def gm(xs): return math.exp(sum(math.log(x) for x in xs) / len(xs))


def fmt_t(x): return f'{x:,.2f}' if x >= 100 else f'{x:,.3f}'


def build(cfg, refs, used, excluded, pending, anomalies, notes, refrows, meta):
    camp = refs['campaign']['means']
    # pools[track][arm][stage][variant] -> [times]
    pools = {}
    for u in used:
        pools.setdefault(u['track'], {}).setdefault(u['arm'], {}).setdefault(u['stage'], {}).setdefault(u['variant'], []).append(u['time'])

    def arm_value(track, arm, stage):
        """-> (mean, n, variant) or None"""
        if track == 'campaign' or (arm == 'Plain' and cfg['tracks'][track]['plain_from'] in ('campaign', 'references')):
            r = camp.get(arm, {}).get(stage)
            return (r['mean'], r['n'], 'a' if arm != 'Plain' else '-') if r else None
        vs = pools.get(track, {}).get(arm, {}).get(stage, {})
        order = ['-'] if arm == 'Plain' else cfg['tracks'][track]['variant_order']
        for v in order:
            if vs.get(v): return (sum(vs[v]) / len(vs[v]), len(vs[v]), v)
        return None

    def cell(track, arm, stage):
        a, p = arm_value(track, arm, stage), arm_value(track, 'Plain', stage)
        if not a or not p: return None
        return {'r': a[0] / p[0], 'na': a[1], 'np': p[1], 'v': a[2]}

    def show(c, track):
        if c is None: return '—'
        v = '' if track == 'campaign' else f"{c['v']}; "
        return f"{c['r']:.3f} ({v}N={c['na']}/{c['np']})"

    TR = [t for t in ('gap', 'nb', 'vkc') if t in cfg['tracks']]
    cols = [(t, arm) for t in ['campaign'] + TR for arm in ('Full', '+Spatial')]
    out = []
    W = out.append
    W('# Line B final results table (generated)')
    W('')
    W(f"Generated {meta['when']} by `gen-table.py` (sha16 {meta['gen']}), sessions.json {meta['ses']}, references.json {meta['ref']}; "
      f"captures under `$CAPSTONE_HDD/b5b2linux`. Regenerate: `python3 -I gen-table.py` in final-table/. Do not edit by hand.")
    W('')
    W('Each cell: Full/Plain (F/P) or +Spatial/Plain (S/P) as a ratio of means, then (variant; N arm / N Plain). '
      'Variant a = the campaign B5TL1 build, b = the auipcgp build; a track takes '
      + ', '.join(f"{t}: {'>'.join(cfg['tracks'][t]['variant_order'])}" for t in TR)
      + ' (first variant with data); (a) and (b) are never pooled, and both are listed in the detail tables. "—" = no reading.')
    W('')
    W('Plain denominators: ' + '; '.join(f"{cfg['tracks'][t]['label']}: {cfg['tracks'][t]['seals']}" for t in ['campaign'] + TR) + '.')
    W('')
    hdr = ['stage', 'P1 measured', 'P1 tick-free'] + [f"{cfg['tracks'][t]['label']} {'F/P' if a == 'Full' else 'S/P'}" for t, a in cols]
    W('| ' + ' | '.join(hdr) + ' |'); W('|' + '---|' * len(hdr))
    P = refs['paper']
    cells = {}
    for stage, sname in STAGES:
        row = [sname + (' (not in the geomean)' if stage == 'perl_makerand' else '')]
        for k in ('P1_measured', 'P1_tickfree'):
            x = P[k].get(stage); row.append('—' if x is None else (repr(x) if k == 'P1_tickfree' else f'{x:.3f}'))
        for t, a in cols:
            c = cell(t, a, stage); cells[(t, a, stage)] = c; row.append(show(c, t))
        W('| ' + ' | '.join(row) + ' |')
    row = ['**geomean, 8 paper stages**']
    for k in ('P1_measured', 'P1_tickfree'):
        xs = [P[k].get(s) for s in PAPER8]
        row.append(f'{gm(xs):.4f}' if all(x is not None for x in xs) else 'incomplete')
    gnotes = []
    for t, a in cols:
        miss = [SNAME[s] for s in PAPER8 if cells[(t, a, s)] is None]
        if miss: row.append('incomplete: missing ' + ', '.join(miss)); continue
        row.append(f"**{gm([cells[(t, a, s)]['r'] for s in PAPER8]):.4f}**")
        if t != 'campaign':
            vv = {}
            for s in PAPER8: vv.setdefault(cells[(t, a, s)]['v'], []).append(SNAME[s])
            gnotes.append(f"{cfg['tracks'][t]['label']} {'F/P' if a == 'Full' else 'S/P'}: " + '; '.join(f'({v}) on {", ".join(ss)}' for v, ss in sorted(vv.items())))
    W('| ' + ' | '.join(row) + ' |')
    meta['cells'] = {f'{t}|{a}|{s}': c for (t, a, s), c in cells.items()}
    meta['geomean'] = {f'{t}|{a}': (None if any(cells[(t, a, s)] is None for s in PAPER8) else gm([cells[(t, a, s)]['r'] for s in PAPER8]))
                       for t, a in cols}
    W('')
    W('The 8 paper stages are gcc train01, imagick, perlbench full test, lbm, nab, xz, mcf and x264 (perlbench makerand is shown, '
      'never averaged). A geomean is printed only when all 8 cells of its column are present.')
    if gnotes: W('Variants inside each complete geomean: ' + ' | '.join(gnotes) + '.')
    W('')
    W(f"Paper columns: {P['source']}.")
    W('')
    # detail per track
    for t in TR:
        W(f"## Detail: {cfg['tracks'][t]['label']} ({cfg['tracks'][t]['seals']})")
        W('')
        W('| stage | arm | variant | N | mean, s | min–max, s | / Plain | Plain mean, s (N) |')
        W('|---|---|---|---|---|---|---|---|')
        any_ = False
        for stage, sname in STAGES:
            p = arm_value(t, 'Plain', stage)
            for arm in ARMS:
                vs = pools.get(t, {}).get(arm, {}).get(stage, {})
                for v in sorted(vs):
                    xs = vs[v]; m = sum(xs) / len(xs); any_ = True
                    W(f"| {sname} | {arm} | {v} | {len(xs)} | {fmt_t(m)} | {fmt_t(min(xs))}–{fmt_t(max(xs))} | "
                      f"{'—' if (not p or arm == 'Plain') else f'{m / p[0]:.4f}'} | {'—' if not p else f'{fmt_t(p[0])} ({p[1]})'} |")
        if not any_: W('| — | — | — | — | — | — | — | — |')
        W('')
    W('## Campaign reference means (copied, never recomputed)')
    W('')
    W('| stage | Full, s (N) | +Spatial, s (N) | Plain, s (N) | F/P | S/P |')
    W('|---|---|---|---|---|---|')
    for stage, sname in STAGES:
        v = [camp.get(a, {}).get(stage) for a in ARMS]
        f = lambda r: '—' if not r else f"{fmt_t(r['mean'])} ({r['n']})"
        rr = lambda r: '—' if not (r and v[2]) else f"{r['mean'] / v[2]['mean']:.4f}"
        W(f'| {sname} | {f(v[0])} | {f(v[1])} | {f(v[2])} | {rr(v[0])} | {rr(v[1])} |')
    W('')
    W('Sources, per mean:')
    W('')
    for arm in ARMS:
        for stage, sname in STAGES:
            r = camp.get(arm, {}).get(stage)
            if r: W(f"- {arm} {sname} {fmt_t(r['mean'])} (N={r['n']}): {r['source']}")
    W('')
    # anomalies and exclusions
    W('## Anomalies (ERROR: the run exits 1 while any is listed)')
    W('')
    for a in anomalies: W(f'- ERROR: {a}')
    if not anomalies: W('- none')
    W('')
    W('## Notes')
    W('')
    for n in notes: W(f'- {n}')
    if not notes: W('- none')
    W('')
    W('## Excluded blocks and boots (with the reason) and pending boots')
    W('')
    W('| session | boot | stage | reason |')
    W('|---|---|---|---|')
    for s, b, st, why in excluded: W(f"| {s} | {b} | {SNAME.get(st, st)} | {why} |")
    for s, b, why in pending: W(f'| {s} | {b} | * | PENDING: {why} |')
    if not excluded and not pending: W('| — | — | — | — |')
    W('')
    W('## Appendix A: every time used from a session capture')
    W('')
    W('| track | session | arm | seal | boot | variant | stage | time, s | runs | uart sha16 | accepted as |')
    W('|---|---|---|---|---|---|---|---|---|---|---|')
    for u in sorted(used, key=lambda u: (u['track'], u['session'], u['boot'], PAPER8.index(u['stage']) if u['stage'] in PAPER8 else 9)):
        W(f"| {u['track']} | {u['session']} | {u['arm']} | {u['seal']} | {u['boot']} | {u['variant']} | {SNAME[u['stage']]} | "
          f"{fmt_t(u['time'])} | {u['nruns']} | `{u['sha16']}` | {u['how']} |")
    if not used: W('| — | — | — | — | — | — | — | — | — | — | — |')
    W('')
    W('uart path of each row: `$CAPSTONE_HDD/b5b2linux/<session>-<boot>/uart.txt`.')
    W('')
    W('## Appendix B: the captures behind each campaign reference mean')
    W('')
    W('Each constituent\'s block is re-summed only to check the copied mean (an ERROR above if they disagree); its grade '
      'verdict is shown as recorded (the Plain x264b MISS and the Capstone full-test MISS are the lanes\' accepted readings).')
    W('')
    W('| arm | stage | copied mean, s | constituent capture | its time, s | grade verdict | uart sha16 | cited prefix |')
    W('|---|---|---|---|---|---|---|---|')
    for arm, stage, mean, c, t, verdict, u, pfx in refrows:
        W(f"| {arm} | {SNAME[stage]} | {fmt_t(mean)} | {c} | {'—' if t is None else fmt_t(t)} | {verdict} | "
          f"`{u or 'NO UART'}` | {pfx + (' ok' if (u and u.startswith(pfx)) else ' MISMATCH') if pfx else '—'} |")
    W('')
    return '\n'.join(out) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--sessions', default=os.path.join(HERE, 'sessions.json'))
    ap.add_argument('--references', default=os.path.join(HERE, 'references.json'))
    ap.add_argument('--out', default=os.path.join(HERE, 'table.md'))
    ap.add_argument('--no-cache', action='store_true', help='hash every uart afresh')
    a = ap.parse_args()
    try:
        cfg = json.load(open(a.sessions)); refs = json.load(open(a.references))
    except Exception as e:
        die(f'cannot read the config: {e}')
    sha = Sha16(os.path.join(os.path.dirname(os.path.abspath(a.out)), '.uart-sha16-cache.json'), not a.no_cache)
    used, excluded, pending, anomalies, notes = collect(cfg, sha)
    refrows, ran, rnotes = check_references(refs, sha)
    anomalies += ran; notes += rnotes
    sha.save()
    h16 = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]
    meta = {'when': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
            'gen': h16(os.path.abspath(__file__)), 'ses': h16(a.sessions), 'ref': h16(a.references)}
    text = build(cfg, refs, used, excluded, pending, anomalies, notes, refrows, meta)
    tmp = a.out + '.tmp'; open(tmp, 'w').write(text); os.replace(tmp, a.out)
    # machine-readable twin of the table (the controls read it): same numbers, nothing recomputed
    js = os.path.splitext(a.out)[0] + '.json'
    json.dump({'meta': {k: meta[k] for k in ('when', 'gen', 'ses', 'ref')}, 'cells': meta['cells'], 'geomean': meta['geomean'],
               'used': used, 'excluded': [dict(zip(('session', 'boot', 'stage', 'reason'), e)) for e in excluded],
               'pending': [dict(zip(('session', 'boot', 'reason'), p)) for p in pending], 'notes': notes,
               'anomalies': anomalies}, open(js + '.tmp', 'w'), indent=1, sort_keys=True)
    os.replace(js + '.tmp', js)
    print(f'gen-table: wrote {a.out}: {len(used)} stage readings used, {len(excluded)} excluded, {len(pending)} pending, '
          f'{len(notes)} note(s), {len(anomalies)} ERROR anomal{"y" if len(anomalies) == 1 else "ies"}')
    for x in anomalies: print(f'gen-table: ERROR: {x}')
    sys.exit(1 if anomalies else 0)


if __name__ == '__main__':
    main()
